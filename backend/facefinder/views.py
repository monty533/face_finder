import base64
import binascii
import hashlib
import hmac
import json
import logging
import re
import secrets
import time as system_time
import uuid
from datetime import datetime, time
from urllib.parse import urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from django.contrib.auth import authenticate, logout
from django.contrib.auth.models import User
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.storage import default_storage
from django.core.validators import validate_email
from django.db import IntegrityError, transaction
from django.db.models import Count, Q
from django.http import HttpResponseRedirect, JsonResponse, StreamingHttpResponse
from django.utils.dateparse import parse_date
from django.utils import timezone
from django.utils.timezone import make_aware
from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated

from .integrations import CreditExhaustedError, FaceApiError, capture_verification, export_data, generate_export_token, generate_ipv_token, generate_verification_qr, initiate_request, transaction_information, verification_redirect, verification_session
from .models import AuditLog, Company, CompanyMember, CreditLedger, Credential, IPVTransaction, MediaAsset, VerificationRequest, normalize_location_policy
from .jwt_auth import JWTError, create_token_pair, decode_jwt, revoke_jwt
from .security import decrypt_client_secret, encrypt_client_secret


logger = logging.getLogger(__name__)


def verification_frontend_origin(request):
    """Use the local Vite UI for loopback requests, otherwise the public host."""
    request_host = (urlparse(f"//{request.get_host()}").hostname or "").lower()
    if request_host in {"localhost", "127.0.0.1", "::1"}:
        return "http://localhost:5173"
    return request.build_absolute_uri("/").rstrip("/")


def text(value):
    return value.strip() if isinstance(value, str) else ""


def password_validation_error(value):
    if not isinstance(value, str) or len(value) < 8:
        return "Password must be at least 8 characters."
    if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
        return "Password must contain at least one letter and one number."
    return ""


def boolean(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"1", "true", "yes", "on"}


def callback_validation_error(redirect_url):
    if redirect_url:
        parsed = None
        try:
            parsed = urlparse(redirect_url)
            hostname = parsed.hostname
        except ValueError:
            hostname = None
        if not parsed or parsed.scheme not in {"http", "https"} or not hostname:
            return "redirect_url must be a valid http or https URL."
    return ""


def webhook_validation_error(webhook_url, enabled=False):
    if enabled and not webhook_url:
        return "Webhook URL is required when webhook is enabled."
    if webhook_url:
        parsed = None
        try:
            parsed = urlparse(webhook_url)
            hostname = parsed.hostname
        except ValueError:
            hostname = None
        if not parsed or parsed.scheme not in {"http", "https"} or not hostname:
            return "Webhook URL is not valid."
    return ""


def _save_webhook_status(transaction, webhook_url, *, status_code=None, error="", sent_fields=(), called=True):
    raw_data = dict(transaction.raw_data or {})
    webhook_data = dict(raw_data.get("webhook") or {})
    webhook_data.update({
        "called": called,
        "url": webhook_url,
        "status_code": status_code,
        "success": bool(status_code is not None and 200 <= status_code < 300),
        "error": error or None,
        "sent_fields": sorted(set(sent_fields)),
        "updated_at": timezone.now().isoformat(),
    })
    raw_data["webhook"] = webhook_data
    transaction.raw_data = raw_data
    transaction.save(update_fields=["raw_data", "updated_at"])


def _send_capture_webhook(request, transaction_id):
    transaction = IPVTransaction.objects.select_related("credential").filter(transaction_id=transaction_id).first()
    if not transaction or not transaction.credential:
        logger.warning("verification_webhook_skipped transaction_id=%s reason=transaction_or_credential_not_found", transaction_id)
        return

    configured_webhook_url = text(transaction.credential.webhook_url)
    if configured_webhook_url:
        webhook_error = webhook_validation_error(configured_webhook_url, enabled=True)
        if webhook_error:
            _save_webhook_status(
                transaction,
                configured_webhook_url,
                error=webhook_error,
                called=False,
            )
            logger.warning(
                "verification_webhook_skipped transaction_id=%s reason=invalid_webhook_url",
                transaction_id,
            )
            return

    payload = {"transaction_id": transaction_id}
    actual_asset_types = []
    if transaction.credential.capture_image and transaction.image_url:
        actual_asset_types.append(MediaAsset.IMAGE)
    if transaction.credential.capture_video and transaction.video_url:
        actual_asset_types.append(MediaAsset.VIDEO)

    assets = MediaAsset.objects.filter(
        transaction=transaction,
        asset_type__in=actual_asset_types,
    ).order_by("asset_id")
    for asset in assets:
        if not asset.storage_key or f"{asset.asset_type}_base64" in payload:
            continue
        with default_storage.open(asset.storage_key, "rb") as stored_file:
            payload[f"{asset.asset_type}_base64"] = base64.b64encode(stored_file.read()).decode("ascii")

    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    webhook_url = configured_webhook_url or request.build_absolute_uri(
        "/api/backend/webhooks/verification/"
    )
    if len(body) > settings.WEBHOOK_MAX_PAYLOAD_BYTES:
        error = "Webhook payload exceeds configured maximum."
        _save_webhook_status(
            transaction,
            webhook_url,
            error=error,
            sent_fields=payload.keys(),
            called=False,
        )
        logger.warning(
            "verification_webhook_skipped transaction_id=%s reason=payload_too_large bytes=%s limit=%s",
            transaction_id,
            len(body),
            settings.WEBHOOK_MAX_PAYLOAD_BYTES,
        )
        return

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "FaceFinder-Verification-Webhook/1.0",
        "X-FaceFinder-Event": "verification.completed",
    }
    if settings.WEBHOOK_REQUIRE_SIGNATURE:
        try:
            secret = decrypt_client_secret(transaction.credential.client_secret_encrypted)
            signature = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        except Exception as error:
            _save_webhook_status(
                transaction,
                webhook_url,
                error="Unable to sign webhook payload.",
                sent_fields=payload.keys(),
                called=False,
            )
            logger.warning(
                "verification_webhook_skipped transaction_id=%s reason=signature_failed error=%s",
                transaction_id,
                error,
            )
            return
        headers["X-FaceFinder-Signature"] = f"sha256={signature}"

    webhook_request = Request(
        webhook_url,
        data=body,
        headers=headers,
        method="POST",
    )
    sent_fields = list(payload.keys())
    try:
        with urlopen(webhook_request, timeout=settings.WEBHOOK_TIMEOUT_SECONDS) as response:
            status_code = response.getcode()
            _save_webhook_status(
                transaction,
                webhook_url,
                status_code=status_code,
                sent_fields=sent_fields,
            )
            logger.info(
                "verification_webhook_delivered transaction_id=%s status=%s image_sent=%s video_sent=%s",
                transaction_id,
                status_code,
                "image_base64" in payload,
                "video_base64" in payload,
            )
    except HTTPError as error:
        _save_webhook_status(
            transaction,
            webhook_url,
            status_code=error.code,
            error=str(error),
            sent_fields=sent_fields,
        )
        logger.warning(
            "verification_webhook_failed transaction_id=%s status=%s reason=%s",
            transaction_id,
            error.code,
            error,
        )
    except (URLError, TimeoutError, OSError) as error:
        _save_webhook_status(
            transaction,
            webhook_url,
            error=str(error),
            sent_fields=sent_fields,
        )
        logger.warning("verification_webhook_failed transaction_id=%s reason=%s", transaction_id, error)


def request_value(data, *keys, default=None):
    for key in keys:
        if key in data:
            return data.get(key)
    return default


def current_member(request):
    member = CompanyMember.objects.select_related("company").filter(user=request.user, is_active=True).first()
    if member:
        member.user = request.user
    return member


def can_manage_company(member):
    return bool(member and text(member.role).lower() in {CompanyMember.OWNER, CompanyMember.ADMIN})


def is_company_owner(member):
    return bool(member and text(member.role).lower() == CompanyMember.OWNER)


def company_data(company):
    return {
        "company_id": company.company_id,
        "company_name": company.company_name,
        "company_email": company.company_email,
        "slug": company.slug,
        "face_verification_credits": company.face_verification_credits,
        "video_verification_credits": company.video_verification_credits,
        "created_at": company.created_at.isoformat(),
    }


def member_data(member):
    return {
        "member_id": member.member_id,
        "email": member.user.email,
        "first_name": member.first_name,
        "last_name": member.last_name,
        "phone": member.phone,
        "role": text(member.role).lower(),
        "is_active": member.is_active,
        "created_at": member.created_at.isoformat(),
    }


def credential_data(credential, include_secret=False):
    data = {
        "credential_id": credential.credential_id,
        "client_id": credential.client_id,
        "capture_image": credential.capture_image,
        "capture_video": credential.capture_video,
        "auto_capture": credential.auto_capture,
        "video_with_auto_capture": credential.auto_capture,
        "check_location": credential.check_location,
        "check_spoofing": credential.check_spoofing,
        "glasses_detection": credential.glasses_detection,
        "face_center_check": credential.face_center_check,
        "eyes_open_strict": credential.eyes_open_strict,
        "open_mouth": credential.open_mouth,
        "multiple_faces": credential.multiple_faces,
        "hand_on_face": credential.hand_on_face,
        "face_brightness": credential.face_brightness,
        "is_face_upside_down": credential.is_face_upside_down,
        "face_mask": credential.face_mask,
        "nakedness_detection": credential.nakedness_detection,
        "gender_check": credential.gender_check,
        "age_check": credential.age_check,
        "mail_alert": credential.mail_alert,
        "location_to_check": normalize_location_policy(credential.location_to_check),
        "video_time": credential.video_time,
        "redirect_url": credential.redirect_url,
        "enable_webhook": credential.enable_webhook,
        "webhook_url": credential.webhook_url,
        "is_active": credential.is_active,
        "created_at": credential.created_at.isoformat(),
    }
    data.update({
        "spoofing_detection": credential.check_spoofing,
        "send_mail_notification": credential.mail_alert,
        "eyes_open_strict_check": credential.eyes_open_strict,
        "open_mouth_check": credential.open_mouth,
        "nakedness_check": credential.nakedness_detection,
        "multi_face_strict_check": credential.multiple_faces,
        "face_mask_detection": credential.face_mask,
    })
    if include_secret:
        data["client_secret"] = decrypt_client_secret(credential.client_secret_encrypted)
    return data


def create_generated_credential(company):
    for _ in range(5):
        client_id = f"ff_{secrets.token_urlsafe(18)}"
        client_secret = secrets.token_urlsafe(48)
        try:
            with transaction.atomic():
                return Credential.objects.create(
                    company=company,
                    client_id=client_id,
                    client_secret_encrypted=encrypt_client_secret(client_secret),
                )
        except IntegrityError:
            continue
    raise IntegrityError("Unable to generate a unique client ID.")


def ensure_company_credential(company):
    credentials = company.credentials.order_by("credential_id")
    credential = credentials.first()
    if credential:
        return credential
    # A summary and a credentials request can arrive together on first use.
    with transaction.atomic():
        Company.objects.select_for_update().only("pk").get(pk=company.pk)
        return credentials.first() or create_generated_credential(company)


def create_company_username(slug):
    while True:
        username = f"{slug[:113]}_{uuid.uuid4()}"
        if not User.objects.filter(username=username).exists():
            return username


def transaction_data(item):
    return {
        "transaction_pk": item.transaction_pk,
        "transaction_id": item.transaction_id,
        "latitude": str(item.latitude) if item.latitude is not None else None,
        "longitude": str(item.longitude) if item.longitude is not None else None,
        "status": item.status,
        "location": item.location,
        "image_url": item.image_url,
        "video_url": item.video_url,
        "created_at": item.created_at.isoformat(),
    }


@api_view(["GET"])
@permission_classes([AllowAny])
def health(request):
    return JsonResponse({"status": "ok", "service": "facefinder-api"})


def direct_face_api_response(request, callback):
    try:
        return JsonResponse(callback(), safe=False)
    except CreditExhaustedError as error:
        logger.warning("direct_face_api_credit_exhausted path=%s error=%s", request.path, error)
        return JsonResponse({"detail": str(error)}, status=402)
    except FaceApiError as error:
        logger.warning("direct_face_api_error path=%s error=%s", request.path, error)
        return JsonResponse({"detail": str(error)}, status=401)


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def generate_ipv_token_view(request):
    client_id = text(request.data.get("client_id"))
    client_secret = text(request.data.get("client_secret"))
    if not client_id or not client_secret:
        logger.warning("ipv_token_request_rejected reason=missing_credentials")
        return JsonResponse({"detail": "client_id and client_secret are required."}, status=400)
    logger.info("ipv_token_request client_id=%s", client_id)
    return direct_face_api_response(request, lambda: generate_ipv_token(client_id, client_secret))


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def initiate_request_view(request):
    token = text(request.headers.get("token"))
    if not token:
        logger.warning("initiate_request_rejected reason=missing_token")
        return JsonResponse({"detail": "token header is required."}, status=401)
    logger.info("initiate_request_received")
    verification_origin = verification_frontend_origin(request)
    return direct_face_api_response(request, lambda: initiate_request(token, request.data, verification_origin))


@api_view(["GET"])
@authentication_classes([])
@permission_classes([AllowAny])
def verification_session_view(request):
    transaction_id = text(request.query_params.get("hash"))
    qr_uid = text(request.query_params.get("qr_uid"))
    if not transaction_id:
        return JsonResponse({"detail": "hash is required."}, status=400)
    try:
        data = verification_session(transaction_id, qr_uid=qr_uid or None)
    except CreditExhaustedError as error:
        logger.warning("verification_session_credit_exhausted transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=402)
    except FaceApiError as error:
        logger.warning("verification_session_rejected reason=%s", error)
        return JsonResponse({"detail": str(error)}, status=410)
    return JsonResponse(data)


@api_view(["GET"])
@authentication_classes([])
@permission_classes([AllowAny])
def transaction_information_view(request, transaction_id):
    qr_uid = text(request.query_params.get("qr_uid"))
    try:
        data = transaction_information(transaction_id, qr_uid=qr_uid or None)
    except CreditExhaustedError as error:
        logger.warning("transaction_information_credit_exhausted transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=402)
    except FaceApiError as error:
        logger.warning("transaction_information_rejected transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=410)
    return JsonResponse({
        "success": True,
        "msg": "Data Fetched successfully",
        "data": data,
    })


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def generate_verification_qr_view(request, transaction_id):
    verification_origin = verification_frontend_origin(request)
    try:
        data = generate_verification_qr(transaction_id, verification_origin)
    except FaceApiError as error:
        logger.warning("verification_qr_rejected transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=410)
    return JsonResponse({
        "code": 200,
        "status": "Success",
        "success": True,
        "msg": "QR generated successfully",
        "data": data,
    })


@api_view(["GET"])
@authentication_classes([])
@permission_classes([AllowAny])
def verification_qr_events_view(request, transaction_id):
    def event_stream():
        yield "event: connected\ndata: {}\n\n"
        # The main URL remains valid for one day; the QR five-minute window
        # starts only when the QR URL is opened.
        deadline = system_time.monotonic() + settings.QR_EVENT_STREAM_MAX_SECONDS
        last_keepalive = system_time.monotonic()
        while system_time.monotonic() < deadline:
            verification = (
                VerificationRequest.objects.select_related("transaction")
                .only("qr_opened_at", "qr_expires_at", "transaction__status")
                .filter(transaction__transaction_id=transaction_id).first()
            )
            if not verification or not verification.transaction:
                yield "event: invalid\ndata: {}\n\n"
                return

            now = timezone.now()
            if verification.transaction.status == IPVTransaction.CAPTURED:
                yield "event: completed\ndata: {}\n\n"
                return
            if verification.qr_opened_at and verification.qr_expires_at and verification.qr_expires_at > now:
                payload = json.dumps({"expires_at": verification.qr_expires_at.isoformat()})
                yield f"event: qr_opened\ndata: {payload}\n\n"
                return
            if verification.qr_expires_at and verification.qr_expires_at <= now:
                yield "event: expired\ndata: {}\n\n"
                return

            if system_time.monotonic() - last_keepalive >= 15:
                yield ": keepalive\n\n"
                last_keepalive = system_time.monotonic()
            system_time.sleep(2)

        yield "event: expired\ndata: {}\n\n"

    response = StreamingHttpResponse(event_stream(), content_type="text/event-stream")
    response["Cache-Control"] = "no-cache, no-transform"
    response["X-Accel-Buffering"] = "no"
    return response


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def capture_verification_view(request, transaction_id):
    image_upload = request.FILES.get("image")
    video_upload = request.FILES.get("video")
    qr_uid = text(request.data.get("qr_uid")) or None
    try:
        latitude = request.data.get("latitude") or None
        longitude = request.data.get("longitude") or None
        if latitude is not None:
            latitude = float(latitude)
        if longitude is not None:
            longitude = float(longitude)
        location = text(request.data.get("location"))
        source = text(request.data.get("source"))
        client_checks = request.data.get("capture_checks")
        if isinstance(client_checks, str):
            try:
                client_checks = json.loads(client_checks)
            except json.JSONDecodeError:
                client_checks = None
        data = capture_verification(
            transaction_id,
            latitude=latitude,
            longitude=longitude,
            client_checks=client_checks,
            location=location,
            source=source,
            image_upload=image_upload,
            video_upload=video_upload,
            qr_uid=qr_uid,
        )
    except CreditExhaustedError as error:
        logger.warning("verification_capture_credit_exhausted transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=402)
    except (FaceApiError, TypeError, ValueError) as error:
        logger.warning("verification_capture_rejected transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=400)

    webhook_enabled = IPVTransaction.objects.filter(
        transaction_id=transaction_id,
        credential__enable_webhook=True,
    ).exists()
    if webhook_enabled:
        try:
            _send_capture_webhook(request, transaction_id)
        except Exception:
            logger.exception("verification_webhook_failed transaction_id=%s reason=unexpected_error", transaction_id)
    else:
        logger.debug("verification_webhook_skipped transaction_id=%s reason=disabled", transaction_id)

    verification_origin = verification_frontend_origin(request)
    try:
        target = verification_redirect(transaction_id, verification_origin)
    except FaceApiError as error:
        logger.error("verification_capture_redirect_failed transaction_id=%s reason=%s", transaction_id, error)
        return JsonResponse({"detail": str(error)}, status=500)
    logger.info("verification_capture_redirecting transaction_id=%s target=%s", transaction_id, target)
    if "application/json" in request.headers.get("Accept", ""):
        return JsonResponse({
            "code": 200,
            "status": "Success",
            "success": True,
            "msg": "Face capture completed successfully",
            "redirect_url": target,
        })
    return HttpResponseRedirect(target)


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def verification_webhook_view(request):
    content_length = request.headers.get("Content-Length")
    try:
        if content_length and int(content_length) > settings.WEBHOOK_MAX_PAYLOAD_BYTES:
            return JsonResponse({"detail": "Webhook payload is too large."}, status=413)
    except (TypeError, ValueError):
        return JsonResponse({"detail": "Invalid Content-Length header."}, status=400)

    payload = request.data if isinstance(request.data, dict) else {}
    transaction_id = text(payload.get("transaction_id"))
    if not transaction_id:
        return JsonResponse({"detail": "transaction_id is required."}, status=400)
    if not IPVTransaction.objects.filter(transaction_id=transaction_id).exists():
        return JsonResponse({"detail": "Transaction not found."}, status=404)

    for field in ("image_base64", "video_base64"):
        value = payload.get(field)
        if value is None:
            continue
        if not isinstance(value, str) or not value:
            return JsonResponse({"detail": f"{field} must be a non-empty base64 string."}, status=400)
        try:
            base64.b64decode(value, validate=True)
        except (ValueError, TypeError, binascii.Error):
            return JsonResponse({"detail": f"Invalid {field}."}, status=400)

    logger.info(
        "verification_webhook_received transaction_id=%s image_present=%s video_present=%s",
        transaction_id,
        bool(payload.get("image_base64")),
        bool(payload.get("video_base64")),
    )
    return JsonResponse({
        "success": True,
        "received": True,
        "transaction_id": transaction_id,
    })


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def generate_export_token_view(request):
    client_id = text(request.data.get("client_id"))
    client_secret = text(request.data.get("client_secret"))
    transaction_id = text(request.data.get("transaction_id"))
    if not client_id or not client_secret:
        logger.warning("export_token_request_rejected reason=missing_credentials")
        return JsonResponse({"detail": "client_id and client_secret are required."}, status=400)
    logger.info("export_token_request client_id=%s transaction_id_present=%s", client_id, bool(transaction_id))
    return direct_face_api_response(request, lambda: generate_export_token(client_id, client_secret, transaction_id))


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def export_data_view(request):
    token = text(request.headers.get("token"))
    if not token:
        logger.warning("export_request_rejected reason=missing_token")
        return JsonResponse({"detail": "token header is required."}, status=401)
    logger.info("export_request_received")
    return direct_face_api_response(request, lambda: export_data(token, request.data))


@api_view(["POST"])
@permission_classes([AllowAny])
def create_company(request):
    company_name = text(request.data.get("company_name"))
    company_email = text(request.data.get("company_email")).lower()
    password = request.data.get("password")
    first_name = text(request.data.get("first_name"))
    last_name = text(request.data.get("last_name"))
    phone = text(request.data.get("phone"))
    logger.info("company_registration_started company_email=%s", company_email or "<missing>")

    if not company_name:
        return JsonResponse({"detail": "Company name is required."}, status=400)
    if not company_email:
        return JsonResponse({"detail": "Company email is required."}, status=400)
    password_error = password_validation_error(password)
    if password_error:
        return JsonResponse({"detail": password_error}, status=400)
    if not first_name or not last_name or not phone:
        return JsonResponse({"detail": "First name, last name, and phone are required."}, status=400)
    try:
        validate_email(company_email)
    except ValidationError:
        return JsonResponse({"detail": "Enter a valid company email."}, status=400)
    if Company.objects.filter(company_name__iexact=company_name).exists():
        return JsonResponse({"detail": "A company with this name already exists."}, status=409)
    if Company.objects.filter(company_email__iexact=company_email).exists() or User.objects.filter(email__iexact=company_email).exists():
        return JsonResponse({"detail": "A company or member with this email already exists."}, status=409)

    from django.utils.text import slugify

    slug = slugify(company_name)
    if not slug:
        return JsonResponse({"detail": "Company name must contain letters or numbers."}, status=400)
    if Company.objects.filter(slug=slug).exists():
        return JsonResponse({"detail": "A company with this workspace slug already exists."}, status=409)

    try:
        with transaction.atomic():
            company = Company.objects.create(company_name=company_name, company_email=company_email, slug=slug)
            credential = create_generated_credential(company)
            user = User.objects.create_user(
                username=create_company_username(slug),
                email=company_email,
                password=password,
                first_name=first_name,
                last_name=last_name,
            )
            member = CompanyMember.objects.create(
                company=company,
                user=user,
                first_name=first_name,
                last_name=last_name,
                phone=phone,
                role=CompanyMember.OWNER,
            )
            AuditLog.objects.create(company=company, member=member, action="company.created")
            AuditLog.objects.create(
                company=company,
                member=member,
                action="credential.created",
                metadata={"credential_id": credential.credential_id},
            )
    except IntegrityError:
        logger.exception("company_registration_failed reason=integrity_error company_email=%s", company_email)
        return JsonResponse({"detail": "A company or member with these details already exists."}, status=409)

    logger.info("company_registration_succeeded company_id=%s credential_id=%s", company.company_id, credential.credential_id)
    return JsonResponse(
        {
            "company": company_data(company),
            "member": member_data(member),
            "credential": credential_data(credential, include_secret=True),
        },
        status=201,
    )


@api_view(["POST"])
@permission_classes([AllowAny])
def login_view(request):
    email = text(request.data.get("email")).lower()
    password = request.data.get("password")
    logger.info("login_started email=%s", email or "<missing>")
    if not email or not isinstance(password, str):
        logger.warning("login_rejected reason=missing_credentials email=%s", email or "<missing>")
        return JsonResponse({"detail": "Email and password are required."}, status=400)

    user = User.objects.filter(email__iexact=email, is_active=True).first()
    authenticated = user and authenticate(request, username=user.username, password=password)
    if not authenticated:
        logger.warning("login_failed reason=invalid_credentials email=%s", email)
        return JsonResponse({"detail": "Invalid email or password."}, status=401)

    member = CompanyMember.objects.select_related("company", "user").filter(user=user, is_active=True).first()
    if not member:
        logger.warning("login_rejected reason=no_active_membership user_id=%s", user.pk)
        return JsonResponse({"detail": "This account has no active company membership."}, status=403)
    AuditLog.objects.create(company=member.company, member=member, action="auth.login")
    tokens, _, _ = create_token_pair(user)
    logger.info("login_succeeded user_id=%s company_id=%s", user.pk, member.company.company_id)
    return JsonResponse({"company": company_data(member.company), "member": member_data(member), "tokens": tokens})


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def logout_view(request):
    access_payload = None
    access_header = request.headers.get("Authorization", "")
    if access_header.lower().startswith("bearer "):
        try:
            access_payload = decode_jwt(access_header.split(" ", 1)[1].strip(), expected_type="access")
        except JWTError:
            access_payload = None

    user = None
    if access_payload:
        user = User.objects.filter(pk=access_payload["user_id"], is_active=True).first()
        revoke_jwt(access_payload, user)

    refresh_token = text(request.data.get("refresh_token"))
    if refresh_token:
        try:
            refresh_payload = decode_jwt(refresh_token, expected_type="refresh")
        except JWTError:
            refresh_payload = None
        if refresh_payload:
            refresh_user = User.objects.filter(pk=refresh_payload["user_id"], is_active=True).first()
            if not user or (refresh_user and refresh_user.pk == user.pk):
                user = refresh_user
                revoke_jwt(refresh_payload, refresh_user)

    member = CompanyMember.objects.select_related("company", "user").filter(user=user, is_active=True).first() if user else None
    if member:
        AuditLog.objects.create(company=member.company, member=member, action="auth.logout")
    logger.info("logout_completed user_id=%s access_token_present=%s refresh_token_present=%s", user.pk if user else None, bool(access_payload), bool(refresh_token))
    logout(request)
    return JsonResponse({"status": "ok"})


@api_view(["POST"])
@authentication_classes([])
@permission_classes([AllowAny])
def refresh_token_view(request):
    refresh_token = text(request.data.get("refresh_token"))
    logger.info("token_refresh_started refresh_token_present=%s", bool(refresh_token))
    try:
        refresh_payload = decode_jwt(refresh_token, expected_type="refresh")
    except JWTError as error:
        logger.warning("token_refresh_failed reason=%s", error)
        return JsonResponse({"detail": str(error)}, status=401)

    user = User.objects.filter(pk=refresh_payload["user_id"], is_active=True).first()
    if not user:
        logger.warning("token_refresh_failed reason=inactive_or_missing_user user_id=%s", refresh_payload["user_id"])
        return JsonResponse({"detail": "User account is inactive or unavailable."}, status=401)

    revoke_jwt(refresh_payload, user)
    tokens, _, _ = create_token_pair(user)
    logger.info("token_refresh_succeeded user_id=%s", user.pk)
    return JsonResponse({"tokens": tokens})


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def me(request):
    member = current_member(request)
    if not member:
        logger.warning("current_user_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)
    logger.debug("current_user_loaded user_id=%s company_id=%s", request.user.pk, member.company.company_id)
    return JsonResponse({"company": company_data(member.company), "member": member_data(member)})


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def summary(request):
    member = current_member(request)
    if not member:
        logger.warning("dashboard_summary_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)
    company = member.company
    credential_counts = company.credentials.aggregate(total=Count("pk"), active=Count("pk", filter=Q(is_active=True)))
    if not credential_counts["total"]:
        ensure_company_credential(company)
        credential_counts["active"] = company.credentials.filter(is_active=True).count()
    transaction_counts = company.transactions.aggregate(
        transactions=Count("pk"),
        captured=Count("pk", filter=Q(status=IPVTransaction.CAPTURED)),
        initiated=Count("pk", filter=Q(status=IPVTransaction.INITIATED)),
    )
    logger.debug("dashboard_summary_loaded company_id=%s", company.company_id)
    return JsonResponse({
        "company": company_data(company),
        "members": company.members.filter(is_active=True).count(),
        "credentials": credential_counts["active"],
        **transaction_counts,
        "face_verification_credits": company.face_verification_credits,
        "video_verification_credits": company.video_verification_credits,
    })


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def credits(request):
    member = current_member(request)
    if not member:
        logger.warning("credits_view_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)

    company = member.company
    ledger_entries = (
        CreditLedger.objects.select_related("transaction", "member")
        .only(
            "ledger_id", "credit_type", "action", "amount", "balance_after", "metadata", "created_at",
            "transaction__transaction_id", "member__first_name", "member__last_name",
        )
        .filter(company=company)
        .order_by("-created_at", "-ledger_id")[:50]
    )
    return JsonResponse({
        "face_verification_credits": company.face_verification_credits,
        "video_verification_credits": company.video_verification_credits,
        "can_recharge": is_company_owner(member),
        "ledger": [
            {
                "ledger_id": entry.ledger_id,
                "credit_type": entry.credit_type,
                "action": entry.action,
                "amount": entry.amount,
                "balance_after": entry.balance_after,
                "transaction_id": entry.transaction.transaction_id if entry.transaction else None,
                "actor": f"{entry.member.first_name} {entry.member.last_name}".strip() if entry.member else "System",
                "metadata": entry.metadata,
                "created_at": entry.created_at.isoformat(),
            }
            for entry in ledger_entries
        ],
    })


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def recharge_credits(request):
    member = current_member(request)
    if not is_company_owner(member):
        logger.warning("credit_recharge_rejected reason=owner_only member_id=%s", member.member_id if member else None)
        return JsonResponse({"detail": "Only the company owner can recharge credits."}, status=403)

    credit_type = text(request.data.get("credit_type")).lower()
    amount_value = request.data.get("amount")
    face_amount = request.data.get("face_verification_credits", request.data.get("face_credits", 0))
    video_amount = request.data.get("video_verification_credits", request.data.get("video_credits", 0))
    if amount_value is not None:
        if credit_type not in {"face", "video"}:
            return JsonResponse({"detail": "credit_type must be face or video when amount is provided."}, status=400)
        face_amount = amount_value if credit_type == "face" else 0
        video_amount = amount_value if credit_type == "video" else 0
    try:
        face_amount = int(face_amount or 0)
        video_amount = int(video_amount or 0)
    except (TypeError, ValueError):
        return JsonResponse({"detail": "Credit amounts must be whole numbers."}, status=400)
    if face_amount < 0 or video_amount < 0 or (face_amount == 0 and video_amount == 0):
        return JsonResponse({"detail": "Provide a positive face or video credit amount."}, status=400)

    with transaction.atomic():
        company = Company.objects.select_for_update().get(company_id=member.company_id)
        if face_amount:
            company.face_verification_credits += face_amount
        if video_amount:
            company.video_verification_credits += video_amount
        company.save(update_fields=["face_verification_credits", "video_verification_credits"])
        if face_amount:
            CreditLedger.objects.create(
                company=company,
                credit_type="face",
                action="recharge",
                amount=face_amount,
                balance_after=company.face_verification_credits,
                member=member,
                metadata={"source": "manual_recharge"},
            )
        if video_amount:
            CreditLedger.objects.create(
                company=company,
                credit_type="video",
                action="recharge",
                amount=video_amount,
                balance_after=company.video_verification_credits,
                member=member,
                metadata={"source": "manual_recharge"},
            )
        AuditLog.objects.create(
            company=company,
            member=member,
            action="credits.recharged",
            metadata={"face_credits": face_amount, "video_credits": video_amount},
        )
    logger.info("credits_recharged company_id=%s face=%s video=%s", company.company_id, face_amount, video_amount)
    return JsonResponse({
        "msg": "Credits recharged successfully.",
        "face_verification_credits": company.face_verification_credits,
        "video_verification_credits": company.video_verification_credits,
    })


@api_view(["GET", "POST"])
@permission_classes([IsAuthenticated])
def members(request):
    member = current_member(request)
    if not member:
        logger.warning("members_request_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)

    if request.method == "GET":
        logger.debug("members_list_loaded company_id=%s", member.company.company_id)
        items = member.company.members.select_related("user").only(
            "member_id", "company_id", "first_name", "last_name", "phone", "role", "is_active", "created_at", "user__email",
        )
        return JsonResponse({"members": [member_data(item) for item in items]})

    if not can_manage_company(member):
        logger.warning("member_creation_rejected reason=insufficient_role member_id=%s role=%s", member.member_id, member.role)
        return JsonResponse({"detail": "Only owners and admins can add members."}, status=403)

    email = text(request.data.get("email")).lower()
    password = request.data.get("password")
    first_name = text(request.data.get("first_name"))
    last_name = text(request.data.get("last_name"))
    phone = text(request.data.get("phone"))
    role = text(request.data.get("role")) or CompanyMember.AGENT

    if role not in {CompanyMember.ADMIN, CompanyMember.AGENT, CompanyMember.VIEWER}:
        return JsonResponse({"detail": "Invalid member role."}, status=400)
    password_error = password_validation_error(password)
    if not email or password_error or not first_name or not last_name:
        return JsonResponse({"detail": password_error or "Email, first name, and last name are required."}, status=400)
    try:
        validate_email(email)
    except ValidationError:
        return JsonResponse({"detail": "Enter a valid member email."}, status=400)
    if User.objects.filter(email__iexact=email).exists():
        logger.warning("member_creation_rejected reason=email_exists email=%s", email)
        return JsonResponse({"detail": "A member with this email already exists."}, status=409)

    with transaction.atomic():
        user = User.objects.create_user(
            username=f"member-{member.company.company_id}-{email}"[:150],
            email=email,
            password=password,
            first_name=first_name,
            last_name=last_name,
        )
        created = CompanyMember.objects.create(
            company=member.company,
            user=user,
            first_name=first_name,
            last_name=last_name,
            phone=phone,
            role=role,
        )
        AuditLog.objects.create(company=member.company, member=member, action="member.created", metadata={"member_id": created.member_id})
    logger.info("member_created company_id=%s member_id=%s role=%s", member.company.company_id, created.member_id, role)
    return JsonResponse({"member": member_data(created)}, status=201)


@api_view(["GET", "POST"])
@permission_classes([IsAuthenticated])
def credentials(request):
    member = current_member(request)
    if not member:
        logger.warning("credentials_request_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)

    if request.method == "GET":
        can_view_secret = can_manage_company(member)
        credentials = member.company.credentials.all()
        if not can_view_secret:
            credentials = credentials.defer("client_secret_encrypted")
        items = list(credentials) or [ensure_company_credential(member.company)]
        logger.debug("credentials_list_loaded company_id=%s count=%s role=%s", member.company.company_id, len(items), member.role)
        return JsonResponse({"credentials": [credential_data(item, include_secret=can_view_secret) for item in items]})

    if not can_manage_company(member):
        logger.warning("credential_update_rejected reason=insufficient_role member_id=%s role=%s", member.member_id, member.role)
        return JsonResponse({"detail": "Only owners and admins can manage credentials."}, status=403)

    credential = ensure_company_credential(member.company)
    try:
        video_time = max(1, min(300, int(request.data.get("video_time", 10))))
    except (TypeError, ValueError):
        return JsonResponse({"detail": "Video time must be a number between 1 and 300."}, status=400)

    credential.capture_image = boolean(request_value(request.data, "capture_image"), True)
    credential.capture_video = boolean(request_value(request.data, "capture_video"))
    credential.auto_capture = boolean(
        request_value(request.data, "video_with_auto_capture", "auto_capture"),
        False,
    )
    if not credential.capture_image and not credential.capture_video:
        return JsonResponse({"detail": "Enable image capture or video capture."}, status=400)
    if credential.auto_capture and not credential.capture_video:
        return JsonResponse({"detail": "video_with_auto_capture requires capture_video to be enabled."}, status=400)
    credential.check_location = boolean(request_value(request.data, "check_location"))
    credential.check_spoofing = boolean(request_value(request.data, "check_spoofing", "spoofing_detection"))
    credential.glasses_detection = boolean(request_value(request.data, "glasses_detection"))
    credential.eyes_open_strict = boolean(request_value(request.data, "eyes_open_strict", "eyes_open_strict_check"), True)
    credential.open_mouth = boolean(request_value(request.data, "open_mouth", "open_mouth_check"), False)
    credential.face_mask = boolean(request_value(request.data, "face_mask", "face_mask_detection"))
    credential.nakedness_detection = boolean(request_value(request.data, "nakedness_detection", "nakedness_check"))
    credential.gender_check = boolean(request_value(request.data, "gender_check"))
    credential.age_check = boolean(request_value(request.data, "age_check"))
    credential.mail_alert = boolean(request_value(request.data, "mail_alert", "send_mail_notification"))
    next_webhook_enabled = boolean(
        request_value(request.data, "enable_webhook", "webhook"),
        credential.enable_webhook,
    )
    credential.is_active = boolean(request_value(request.data, "is_active"), True)
    credential.location_to_check = normalize_location_policy(request_value(request.data, "location_to_check", default=credential.location_to_check))
    credential.video_time = video_time
    next_redirect_url = text(request.data.get("redirect_url"))
    callback_error = callback_validation_error(next_redirect_url)
    if callback_error:
        return JsonResponse({"detail": callback_error}, status=400)
    credential.redirect_url = next_redirect_url
    next_webhook_url = text(request_value(request.data, "webhook_url", default=credential.webhook_url))
    webhook_error = webhook_validation_error(next_webhook_url, next_webhook_enabled)
    if webhook_error:
        return JsonResponse({"detail": webhook_error}, status=400)
    credential.enable_webhook = next_webhook_enabled
    credential.webhook_url = next_webhook_url
    credential.save()
    AuditLog.objects.create(company=member.company, member=member, action="credential.updated", metadata={"credential_id": credential.credential_id})
    logger.info("credential_settings_updated company_id=%s credential_id=%s member_id=%s", member.company.company_id, credential.credential_id, member.member_id)
    return JsonResponse({"credential": credential_data(credential, include_secret=True)})


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def rotate_credential_secret(request, credential_id):
    member = current_member(request)
    if not is_company_owner(member):
        logger.warning("credential_rotation_rejected reason=owner_only credential_id=%s member_id=%s", credential_id, member.member_id if member else None)
        return JsonResponse({"detail": "Only the company owner can rotate credentials."}, status=403)
    credential = member.company.credentials.filter(credential_id=credential_id, is_active=True).first()
    if not credential:
        return JsonResponse({"detail": "Credential not found."}, status=404)

    client_secret = secrets.token_urlsafe(48)
    credential.client_secret_encrypted = encrypt_client_secret(client_secret)
    credential.save(update_fields=["client_secret_encrypted", "updated_at"])
    AuditLog.objects.create(
        company=member.company,
        member=member,
        action="credential.secret_rotated",
        metadata={"credential_id": credential.credential_id},
    )
    logger.info("credential_secret_rotated company_id=%s credential_id=%s member_id=%s", member.company.company_id, credential.credential_id, member.member_id)
    return JsonResponse({"credential": credential_data(credential, include_secret=True)})


@api_view(["PATCH", "DELETE"])
@permission_classes([IsAuthenticated])
def credential_detail(request, credential_id):
    member = current_member(request)
    if not can_manage_company(member):
        logger.warning("credential_detail_rejected reason=insufficient_role credential_id=%s member_id=%s", credential_id, member.member_id if member else None)
        return JsonResponse({"detail": "Only owners and admins can manage credentials."}, status=403)
    credential = member.company.credentials.filter(credential_id=credential_id).first()
    if not credential:
        return JsonResponse({"detail": "Credential not found."}, status=404)
    if request.method == "DELETE":
        credential.is_active = False
        credential.save(update_fields=["is_active", "updated_at"])
        AuditLog.objects.create(company=member.company, member=member, action="credential.disabled", metadata={"credential_id": credential.credential_id})
        logger.info("credential_disabled company_id=%s credential_id=%s member_id=%s", member.company.company_id, credential.credential_id, member.member_id)
        return JsonResponse({"status": "disabled"})

    for field in (
        "capture_image", "capture_video", "auto_capture", "check_location", "check_spoofing",
        "glasses_detection", "eyes_open_strict", "open_mouth",
        "face_mask", "nakedness_detection", "mail_alert", "is_active",
        "gender_check", "enable_webhook",
        "age_check",
    ):
        aliases = {
            "auto_capture": ("video_with_auto_capture", "auto_capture"),
            "check_spoofing": ("check_spoofing", "spoofing_detection"),
            "eyes_open_strict": ("eyes_open_strict", "eyes_open_strict_check"),
            "open_mouth": ("open_mouth", "open_mouth_check"),
            "multiple_faces": ("multiple_faces", "multi_face_strict_check"),
            "face_mask": ("face_mask", "face_mask_detection"),
            "nakedness_detection": ("nakedness_detection", "nakedness_check"),
            "mail_alert": ("mail_alert", "send_mail_notification"),
            "enable_webhook": ("enable_webhook", "webhook"),
        }
        field_value = request_value(request.data, *(aliases.get(field, (field,))))
        if field_value is not None:
            setattr(credential, field, boolean(field_value))
    for field in ("redirect_url", "webhook_url"):
        if field in request.data:
            setattr(credential, field, text(request.data.get(field)))
    if "location_to_check" in request.data:
        credential.location_to_check = normalize_location_policy(request.data.get("location_to_check"))
    if "video_time" in request.data:
        credential.video_time = max(1, min(300, int(request.data.get("video_time"))))
    if "client_secret" in request.data and text(request.data.get("client_secret")):
        secret = text(request.data.get("client_secret"))
        credential.client_secret_encrypted = encrypt_client_secret(secret)
    callback_error = callback_validation_error(credential.redirect_url)
    if callback_error:
        return JsonResponse({"detail": callback_error}, status=400)
    webhook_error = webhook_validation_error(credential.webhook_url, credential.enable_webhook)
    if webhook_error:
        return JsonResponse({"detail": webhook_error}, status=400)
    if not credential.capture_image and not credential.capture_video:
        return JsonResponse({"detail": "Enable image capture or video capture."}, status=400)
    credential.save()
    AuditLog.objects.create(company=member.company, member=member, action="credential.updated", metadata={"credential_id": credential.credential_id})
    logger.info("credential_detail_updated company_id=%s credential_id=%s member_id=%s", member.company.company_id, credential.credential_id, member.member_id)
    return JsonResponse({"credential": credential_data(credential)})


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def transactions(request):
    member = current_member(request)
    if not member:
        logger.warning("transactions_request_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)
    queryset = member.company.transactions.defer("raw_data").order_by("-created_at", "-transaction_pk")
    status = text(request.query_params.get("status"))
    if status in {IPVTransaction.INITIATED, IPVTransaction.CAPTURED, IPVTransaction.FAILED}:
        queryset = queryset.filter(status=status)
    from_date = parse_date(text(request.query_params.get("from")))
    to_date = parse_date(text(request.query_params.get("to")))
    if from_date:
        queryset = queryset.filter(created_at__gte=make_aware(datetime.combine(from_date, time.min)))
    if to_date:
        queryset = queryset.filter(created_at__lte=make_aware(datetime.combine(to_date, time.max)))
    try:
        page = max(1, int(request.query_params.get("page", 1)))
        page_size = max(1, min(100, int(request.query_params.get("page_size", 25))))
    except (TypeError, ValueError):
        page, page_size = 1, 25
    total = queryset.count()
    page_count = max(1, (total + page_size - 1) // page_size)
    page = min(page, page_count)
    start = (page - 1) * page_size
    items = queryset[start:start + page_size]
    logger.debug("transactions_loaded company_id=%s page=%s page_size=%s total=%s status=%s", member.company.company_id, page, page_size, total, status or "all")
    return JsonResponse({
        "transactions": [transaction_data(item) for item in items],
        "total": total,
        "page": page,
        "page_size": page_size,
        "page_count": page_count,
        "has_previous": page > 1,
        "has_next": page < page_count,
    })


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def audit_logs(request):
    member = current_member(request)
    if not member:
        logger.warning("audit_logs_request_failed reason=no_active_membership user_id=%s", request.user.pk)
        return JsonResponse({"detail": "No active company membership."}, status=403)
    try:
        requested_page = max(1, int(request.query_params.get("page", 1)))
        page_size = max(5, min(50, int(request.query_params.get("page_size", 10))))
    except (TypeError, ValueError):
        requested_page, page_size = 1, 10

    queryset = (
        member.company.audit_logs.select_related("member__user")
        .only("audit_id", "company_id", "action", "status", "created_at", "member__user__email")
        .order_by("-created_at", "-audit_id")
    )
    total = queryset.count()
    page_count = max(1, (total + page_size - 1) // page_size)
    page = min(requested_page, page_count)
    start = (page - 1) * page_size
    items = queryset[start:start + page_size]
    logger.debug(
        "audit_logs_loaded company_id=%s page=%s page_size=%s total=%s",
        member.company.company_id,
        page,
        page_size,
        total,
    )
    return JsonResponse({
        "audit_logs": [{
            "audit_id": item.audit_id,
            "action": item.action,
            "status": item.status,
            "actor": item.member.email if item.member else "system",
            "created_at": item.created_at.isoformat(),
        } for item in items],
        "total": total,
        "page": page,
        "page_size": page_size,
        "page_count": page_count,
        "has_previous": page > 1,
        "has_next": page < page_count,
    })

