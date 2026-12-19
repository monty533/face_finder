"""Direct verification API implementation.

These functions are used by the public ``/api/backend/...`` endpoints.  They
operate on this application's PostgreSQL data directly; they do not forward a
request to another ``/backend`` URL.
"""

import base64
import binascii
import hashlib
import hmac
import json
import logging
import secrets
import time
import uuid
from datetime import timedelta
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

# pyrefly: ignore[missing-import]
from django.conf import settings
# pyrefly: ignore[missing-import]
from django.core.files.storage import default_storage
# pyrefly: ignore[missing-import]
from django.db import transaction as db_transaction
# pyrefly: ignore[missing-import]
from django.db.models import Q
# pyrefly: ignore[missing-import]
from django.utils import timezone

from .capture_checks import (
    CaptureChecksError,
    verify_image_upload as verify_image_capture_checks_upload,
    verify_video_upload as verify_video_capture_checks_upload,
)
from .models import Company, CreditLedger, Credential, IPVTransaction, MediaAsset, VerificationRequest, normalize_location_policy
from .glasses import GlassesDetectionError, verify_upload as verify_glasses_upload
from .gender import GenderCheckError, verify_upload as verify_gender_check_upload
from .age import AgeCheckError, verify_upload as verify_age_check_upload
from .liveness import LivenessError, verify_upload
from .mask import MaskDetectionError, verify_upload as verify_mask_upload
from .nakedness import NakednessDetectionError, verify_upload as verify_nakedness_upload
from .security import decrypt_client_secret


logger = logging.getLogger(__name__)

TOKEN_LIFETIME_SECONDS = 9000
MAIN_URL_LIFETIME = timedelta(days=1)
QR_LIFETIME = timedelta(minutes=5)

DEFAULT_CAPTURE_POLICY = {
    "minimum_consecutive_passes": 5,
    "thresholds": {
        "too_far": 0.25,
        "too_close": 0.35,
        "rotation": 10.0,
        "dark_check": 60.0,
    },
}

DATABASE_ONLY_CAPTURE_CHECKS = (
    "face_center_check",
    "multiple_faces",
    "hand_on_face",
    "face_brightness",
    "is_face_upside_down",
    "glasses_detection",
    "face_mask",
)


class FaceApiError(Exception):
    """A validation or authorization error for the direct verification API."""


class CreditExhaustedError(FaceApiError):
    """Raised when a company has no credits for the requested verification type."""


def _callback_url(value, field_name):
    value = str(value or "").strip()
    if not value:
        return ""
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise FaceApiError(f"{field_name} must be a valid http or https URL.")
    return value


def _encode(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value):
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _signature(message):
    return _encode(hmac.new(settings.SECRET_KEY.encode(), message.encode(), hashlib.sha256).digest())


def _credit_field(credit_type):
    return "video_verification_credits" if credit_type == CreditLedger.VIDEO else "face_verification_credits"


def _credit_label(credit_type):
    return "video verification" if credit_type == CreditLedger.VIDEO else "face verification"


def _credit_types_for_mode(capture_image, capture_video):
    credit_types = []
    if capture_image:
        credit_types.append(CreditLedger.FACE)
    if capture_video:
        credit_types.append(CreditLedger.VIDEO)
    return credit_types


def _credit_type_name(credit_types):
    if set(credit_types) == {CreditLedger.FACE, CreditLedger.VIDEO}:
        return "image_and_video"
    return credit_types[0] if credit_types else ""


def _validate_credential_verification_mode(credential, credit_types):
    configured_types = set(_credit_types_for_mode(credential.capture_image, credential.capture_video))
    requested_types = set(credit_types)
    if not configured_types:
        raise FaceApiError("Enable image capture or video capture for this credential.")
    if not requested_types.issubset(configured_types):
        if CreditLedger.VIDEO in requested_types and CreditLedger.VIDEO not in configured_types:
            raise FaceApiError("Video verification is not enabled for this credential.")
        if CreditLedger.FACE in requested_types and CreditLedger.FACE not in configured_types:
            raise FaceApiError("Face verification is not enabled for this credential.")


def _credit_type_from_settings(request_settings):
    return _credit_type_name(_credit_types_for_mode(request_settings["capture_image"], request_settings["capture_video"]))


def _consume_credits(company_id, credit_types, transaction=None, member=None, reason="verification_request", metadata=None):
    credit_types = list(dict.fromkeys(credit_types))
    company = Company.objects.select_for_update().get(company_id=company_id)
    idempotency_keys = {
        credit_type: f"capture:{transaction.transaction_id}:{credit_type}"
        for credit_type in credit_types
        if transaction is not None and transaction.transaction_id
    }
    existing_credit_types = set(
        CreditLedger.objects.filter(
            idempotency_key__in=list(idempotency_keys.values()),
        ).values_list("credit_type", flat=True)
    )
    pending_credit_types = [
        credit_type for credit_type in credit_types
        if credit_type not in existing_credit_types
    ]
    balances = {}
    for credit_type in pending_credit_types:
        field = _credit_field(credit_type)
        balance = int(getattr(company, field, 0) or 0)
        if balance <= 0:
            raise CreditExhaustedError(
                f"All {_credit_label(credit_type)} credits have been used. Please recharge first."
            )
        balances[credit_type] = balance - 1

    update_fields = []
    for credit_type, balance in balances.items():
        field = _credit_field(credit_type)
        setattr(company, field, balance)
        update_fields.append(field)
        CreditLedger.objects.create(
            company=company,
            credit_type=credit_type,
            action=CreditLedger.CONSUME,
            amount=1,
            balance_after=balance,
            transaction=transaction,
            member=member,
            idempotency_key=idempotency_keys.get(credit_type),
            metadata={"reason": reason, **(metadata or {})},
        )
    if update_fields:
        company.save(update_fields=update_fields)
    return {
        CreditLedger.FACE: int(company.face_verification_credits or 0),
        CreditLedger.VIDEO: int(company.video_verification_credits or 0),
    }


def _credit_balances(company_id):
    company = Company.objects.get(company_id=company_id)
    return {
        CreditLedger.FACE: int(company.face_verification_credits or 0),
        CreditLedger.VIDEO: int(company.video_verification_credits or 0),
    }


def _check_credit_availability(company_id, credit_types):
    balances = _credit_balances(company_id)
    requested_types = list(dict.fromkeys(credit_types))
    logger.info(
        "verification_credit_availability_checked company_id=%s requested_types=%s balances=%s",
        company_id,
        requested_types,
        balances,
    )
    for credit_type in requested_types:
        balance = balances[credit_type]
        if balance <= 0:
            raise CreditExhaustedError(
                f"All {_credit_label(credit_type)} credits have been used. Please recharge first."
            )
    return balances


def _remaining_credit_value(balances, credit_types=None):
    return {
        "face": balances.get(CreditLedger.FACE, 0),
        "video": balances.get(CreditLedger.VIDEO, 0),
    }


def _create_service_token(credential, purpose, transaction_id="", credit_type=None):
    issued_at = int(time.time())
    payload = {
        "token_type": "access",
        "purpose": purpose,
        "exp": issued_at + TOKEN_LIFETIME_SECONDS,
        "iat": issued_at,
        "jti": uuid.uuid4().hex,
        "organization_id": str(credential.company.company_id),
        "credential_profile_id": str(credential.credential_id),
    }
    if transaction_id:
        payload["transaction_id"] = transaction_id
    if credit_type:
        payload["credit_type"] = credit_type

    header = {"alg": "HS256", "typ": "JWT"}
    encoded_header = _encode(json.dumps(header, separators=(",", ":")).encode())
    encoded_payload = _encode(json.dumps(payload, separators=(",", ":")).encode())
    message = f"{encoded_header}.{encoded_payload}"
    logger.info(
        "verification_token_created purpose=%s company_id=%s credential_id=%s",
        purpose,
        credential.company_id,
        credential.credential_id,
    )
    return f"{message}.{_signature(message)}", payload


def _decode_service_token(token, purpose):
    if not isinstance(token, str):
        raise FaceApiError("Invalid token.")
    parts = token.split(".")
    if len(parts) != 3:
        raise FaceApiError("Invalid token.")
    message = f"{parts[0]}.{parts[1]}"
    if not hmac.compare_digest(parts[2], _signature(message)):
        raise FaceApiError("Invalid token signature.")
    try:
        payload = json.loads(_decode(parts[1]))
    except (ValueError, TypeError, binascii.Error) as error:
        raise FaceApiError("Invalid token payload.") from error
    if not isinstance(payload, dict):
        raise FaceApiError("Invalid token payload.")
    if payload.get("token_type") != "access" or payload.get("purpose") != purpose:
        raise FaceApiError("Invalid token purpose.")
    try:
        expires_at = int(payload.get("exp", 0))
    except (TypeError, ValueError) as error:
        raise FaceApiError("Invalid token expiry.") from error
    if expires_at <= int(time.time()):
        raise FaceApiError("Token has expired.")

    credential = Credential.objects.select_related("company").filter(
        credential_id=payload.get("credential_profile_id"),
        company_id=payload.get("organization_id"),
        is_active=True,
    ).first()
    if not credential:
        raise FaceApiError("Credential is inactive or unavailable.")
    return credential, payload


def _credential_for_client(client_id, client_secret):
    credential = Credential.objects.select_related("company").filter(
        client_id=client_id,
        is_active=True,
        company__isnull=False,
    ).first()
    if not credential:
        logger.warning("verification_credentials_rejected reason=unknown_client_id")
        raise FaceApiError("Invalid client credentials.")
    try:
        stored_secret = decrypt_client_secret(credential.client_secret_encrypted)
    except Exception as error:
        raise FaceApiError("Unable to verify client credentials.") from error
    if not secrets.compare_digest(stored_secret, client_secret):
        logger.warning("verification_credentials_rejected reason=invalid_client_secret")
        raise FaceApiError("Invalid client credentials.")
    return credential


def generate_ipv_token(client_id, client_secret):
    credential = _credential_for_client(client_id, client_secret)
    # The initiate payload is the source of truth for verification mode and
    # credit validation. Token generation only authenticates the client.
    token, _ = _create_service_token(credential, "initiate")
    logger.debug(
        "verification_token_created_for_initiate credential_id=%s",
        credential.credential_id,
    )
    return {"token": token}


def _boolean(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _number(value, default, minimum=None, maximum=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if minimum is not None:
        number = max(minimum, number)
    if maximum is not None:
        number = min(maximum, number)
    return number


def _video_time(value, default, capture_video):
    try:
        return max(1 if capture_video else 0, min(300, int(value)))
    except (TypeError, ValueError):
        return default


def _capture_mode(source, credential):
    """Resolve image/video mode while giving supplied capture fields priority."""
    source = source if hasattr(source, "__contains__") else {}
    has_image = "capture_image" in source
    has_video = "capture_video" in source
    if not has_image and not has_video:
        return bool(credential.capture_image), bool(credential.capture_video)
    capture_video = _boolean(source.get("capture_video"), False)
    capture_image = _boolean(source.get("capture_image"), not capture_video)
    return capture_image, capture_video


def _validate_capture_modes(capture_image, capture_video):
    if not capture_image and not capture_video:
        raise FaceApiError("Enable image capture or video capture.")


def _validate_video_auto_capture(capture_video, video_with_auto_capture):
    if video_with_auto_capture and not capture_video:
        raise FaceApiError("video_with_auto_capture requires capture_video to be enabled.")


def _first_value(source, *keys, default=None):
    for key in keys:
        if key in source:
            return source.get(key)
    return default


def _filled_value(source, key, default=None):
    """Use a request value when it is filled; otherwise use the credential value."""
    value = source.get(key) if key in source else None
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    return value


def _capture_policy(value, check_defaults=None):
    source = value if isinstance(value, dict) else {}
    source_thresholds = source.get("thresholds") if isinstance(source.get("thresholds"), dict) else {}
    source_checks = source.get("checks") if isinstance(source.get("checks"), dict) else {}
    defaults = DEFAULT_CAPTURE_POLICY
    default_checks = {**defaults.get("checks", {}), **(check_defaults or {})}
    thresholds = {
        "too_far": _number(source_thresholds.get("too_far"), defaults["thresholds"]["too_far"], 0.01, 0.9),
        "too_close": _number(source_thresholds.get("too_close"), defaults["thresholds"]["too_close"], 0.1, 0.95),
        "rotation": _number(source_thresholds.get("rotation"), defaults["thresholds"]["rotation"], 1, 90),
        "dark_check": _number(source_thresholds.get("dark_check"), defaults["thresholds"]["dark_check"], 1, 255),
    }
    checks = {
        name: _boolean(source_checks.get(name), default_checks[name])
        for name in default_checks
    }
    return {
        "minimum_consecutive_passes": int(_number(source.get("minimum_consecutive_passes"), defaults["minimum_consecutive_passes"], 1, 60)),
        "thresholds": thresholds,
        "checks": checks,
    }


def _policy_check_defaults(source, credential):
    source = source if isinstance(source, dict) else {}
    return {
        "spoofing": _boolean(_first_value(source, "spoofing", "spoofing_detection", "check_spoofing"), credential.check_spoofing),
        "hand_on_face": credential.hand_on_face,
        "face_brightness": credential.face_brightness,
        "is_face_upside_down": credential.is_face_upside_down,
        "glasses_detection": credential.glasses_detection,
        "eyes_open_strict": _boolean(_first_value(source, "eyes_open_strict", "eyes_open_strict_check"), credential.eyes_open_strict),
        "open_mouth": _boolean(_first_value(source, "open_mouth", "open_mouth_check"), credential.open_mouth),
        "face_mask": _boolean(_first_value(source, "face_mask", "face_mask_detection"), credential.face_mask),
    }


def _apply_database_only_capture_checks(capture_policy, credential):
    capture_policy["checks"].update({
        field: bool(getattr(credential, field))
        for field in DATABASE_ONLY_CAPTURE_CHECKS
    })
    # These checks are also controlled only by the credential. The public API
    # uses ``spoofing`` while the model stores it as ``check_spoofing``.
    capture_policy["checks"]["spoofing"] = bool(credential.check_spoofing)
    return capture_policy


def _request_settings(payload, credential):
    payload = dict(payload or {})
    capture_policy = _capture_policy(
        payload.get("capture_policy"),
        _policy_check_defaults(payload, credential),
    )
    _apply_database_only_capture_checks(capture_policy, credential)
    capture_image, capture_video = _capture_mode(payload, credential)
    auto_capture = _boolean(
        _first_value(
            payload,
            "video_with_auto_capture",
            "auto_capture",
            default=credential.auto_capture,
        ),
        credential.auto_capture,
    )
    settings_data = {
        "check_location": _boolean(payload.get("check_location"), credential.check_location),
        "location_to_check": normalize_location_policy(payload.get("location_to_check", credential.location_to_check)),
        "capture_image": capture_image,
        "capture_video": capture_video,
        "auto_capture": auto_capture,
        "video_with_auto_capture": auto_capture,
        "mail_alert": _boolean(_first_value(payload, "mail_alert", "send_mail_notification"), credential.mail_alert),
        "video_time": payload["video_time"] if "video_time" in payload else credential.video_time,
        "redirect_url": _callback_url(
            _filled_value(payload, "redirect_url", credential.redirect_url),
            "redirect_url",
        ),
        "nakedness_detection": _boolean(_first_value(payload, "nakedness_detection", "nakedness_check"), credential.nakedness_detection),
        "gender_check": _boolean(payload.get("gender_check"), credential.gender_check),
        "age_check": _boolean(payload.get("age_check"), credential.age_check),
        "capture_policy": capture_policy,
    }
    _validate_capture_modes(settings_data["capture_image"], settings_data["capture_video"])
    _validate_video_auto_capture(settings_data["capture_video"], settings_data["video_with_auto_capture"])
    settings_data["credit_type"] = _credit_type_from_settings(settings_data)
    settings_data["video_time"] = _video_time(settings_data["video_time"], credential.video_time, settings_data["capture_video"])
    logger.debug(
        "verification_settings_resolved capture_image=%s capture_video=%s check_location=%s",
        settings_data["capture_image"],
        settings_data["capture_video"],
        settings_data["check_location"],
    )
    return settings_data


def _saved_request_settings(transaction, credential):
    raw_data = transaction.raw_data or {}
    saved_settings = raw_data.get("request_settings")
    if not isinstance(saved_settings, dict):
        saved_settings = raw_data
    capture_policy = _capture_policy(
        saved_settings.get("capture_policy"),
        _policy_check_defaults(saved_settings, credential),
    )
    _apply_database_only_capture_checks(capture_policy, credential)
    capture_image, capture_video = _capture_mode(saved_settings, credential)
    _validate_capture_modes(capture_image, capture_video)
    credit_type = _credit_type_from_settings({"capture_image": capture_image, "capture_video": capture_video})
    auto_capture = _boolean(
        _first_value(
            saved_settings,
            "video_with_auto_capture",
            "auto_capture",
            default=credential.auto_capture,
        ),
        credential.auto_capture,
    )
    _validate_video_auto_capture(capture_video, auto_capture)
    return {
        "check_location": _boolean(saved_settings.get("check_location"), credential.check_location),
        "location_to_check": normalize_location_policy(saved_settings.get("location_to_check", credential.location_to_check)),
        "capture_image": capture_image,
        "capture_video": capture_video,
        "auto_capture": auto_capture,
        "video_with_auto_capture": auto_capture,
        "credit_type": credit_type,
        "mail_alert": _boolean(_first_value(saved_settings, "mail_alert", "send_mail_notification"), credential.mail_alert),
        "video_time": _video_time(_first_value(saved_settings, "video_time", default=credential.video_time), credential.video_time, capture_video),
        "redirect_url": _callback_url(
            _filled_value(saved_settings, "redirect_url", credential.redirect_url),
            "redirect_url",
        ),
        "nakedness_detection": _boolean(_first_value(saved_settings, "nakedness_detection", "nakedness_check"), credential.nakedness_detection),
        "gender_check": _boolean(saved_settings.get("gender_check"), credential.gender_check),
        "age_check": _boolean(saved_settings.get("age_check"), credential.age_check),
        "capture_policy": capture_policy,
    }


def initiate_request(token, payload, verification_origin):
    credential, _ = _decode_service_token(token, "initiate")
    payload_keys = sorted(str(key) for key in (payload.keys() if hasattr(payload, "keys") else (payload or {}).keys()))
    logger.info(
        "verification_request_started credential_id=%s company_id=%s payload_keys=%s",
        credential.credential_id,
        credential.company_id,
        payload_keys,
    )
    transaction_id = uuid.uuid4().hex
    now = timezone.now()
    expires_at = now + MAIN_URL_LIFETIME
    request_payload = payload.copy() if hasattr(payload, "copy") else dict(payload or {})
    request_settings = _request_settings(request_payload, credential)
    request_credit_types = _credit_types_for_mode(
        request_settings["capture_image"],
        request_settings["capture_video"],
    )
    logger.debug(
        "verification_request_settings_resolved credential_id=%s capture_image=%s capture_video=%s credit_types=%s check_location=%s",
        credential.credential_id,
        request_settings["capture_image"],
        request_settings["capture_video"],
        request_credit_types,
        request_settings["check_location"],
    )
    _validate_credential_verification_mode(credential, request_credit_types)
    logger.debug(
        "verification_request_mode_validated credential_id=%s configured_image=%s configured_video=%s requested_type=%s",
        credential.credential_id,
        credential.capture_image,
        credential.capture_video,
        request_settings["credit_type"],
    )
    logger.debug(
        "verification_request_type_resolved credential_id=%s request_type=%s payload_capture_image=%s payload_capture_video=%s",
        credential.credential_id,
        request_settings["credit_type"],
        request_payload.get("capture_image", "<credential>"),
        request_payload.get("capture_video", "<credential>"),
    )
    remaining_balances = _check_credit_availability(credential.company_id, request_credit_types)
    remaining_credits = _remaining_credit_value(remaining_balances, request_credit_types)
    logger.info(
        "verification_request_credit_check_passed credential_id=%s company_id=%s credit_type=%s remaining_credits=%s",
        credential.credential_id,
        credential.company_id,
        request_settings["credit_type"],
        remaining_credits,
    )
    raw_data = {"request_settings": request_settings}
    with db_transaction.atomic():
        item = IPVTransaction.objects.create(
            company=credential.company,
            credential=credential,
            transaction_id=transaction_id,
            status=IPVTransaction.INITIATED,
            raw_data=raw_data,
            created_at=now,
        )
        VerificationRequest.objects.create(
            company=credential.company,
            credential=credential,
            transaction=item,
            token_hash=hashlib.sha256(transaction_id.encode()).hexdigest(),
            expires_at=expires_at,
        )
    logger.debug(
        "verification_request_records_created transaction_id=%s credential_id=%s company_id=%s expires_at=%s",
        transaction_id,
        credential.credential_id,
        credential.company_id,
        expires_at.isoformat(),
    )
    logger.info(
        "verification_request_created transaction_id=%s company_id=%s credential_id=%s credit_type=%s remaining_credits=%s",
        transaction_id,
        credential.company_id,
        credential.credential_id,
        request_settings["credit_type"],
        remaining_credits,
    )
    logger.info(
        "verification_request_settings_saved transaction_id=%s check_location=%s capture_image=%s capture_video=%s",
        transaction_id,
        request_settings["check_location"],
        request_settings["capture_image"],
        request_settings["capture_video"],
    )
    logger.info(
        "verification_capture_policy_saved transaction_id=%s minimum_consecutive_passes=%s checks=%s",
        transaction_id,
        request_settings["capture_policy"]["minimum_consecutive_passes"],
        request_settings["capture_policy"]["checks"],
    )
    return {
        "code": 200,
        "status": "Success",
        "success": True,
        "msg": "Your Request Initiated successfully",
        "data": {
            "url": f"{verification_origin.rstrip('/')}?hash={item.transaction_id}",
            "transaction_id": item.transaction_id,
            "verification_type": request_settings["credit_type"],
            "remaining_credits": remaining_credits,
        },
    }


def _verification_request_queryset(transaction_id, qr_uid=None):
    # The main verification URL is valid for one day. QR links have their own
    # five-minute expiry and are restricted below when qr_uid is provided.
    verification_query = VerificationRequest.objects.select_related("transaction", "credential").filter(
        transaction__transaction_id=transaction_id,
        transaction__status=IPVTransaction.INITIATED,
        used_at__isnull=True,
        expires_at__gt=timezone.now(),
    )
    if qr_uid:
        try:
            qr_uid = uuid.UUID(str(qr_uid))
        except (TypeError, ValueError, AttributeError) as error:
            raise FaceApiError("QR code is invalid.") from error
        verification_query = verification_query.filter(qr_uid=qr_uid).filter(
            Q(qr_expires_at__isnull=True) | Q(qr_expires_at__gt=timezone.now()),
        )
    return verification_query


def _verification_status_error(transaction_id, qr_uid=None):
    transaction = IPVTransaction.objects.filter(transaction_id=transaction_id).first()
    if not transaction:
        return FaceApiError("Verification link is invalid.")

    verification = VerificationRequest.objects.filter(transaction=transaction).first()
    if not verification:
        return FaceApiError("Verification link is invalid.")

    now = timezone.now()
    if transaction.status == IPVTransaction.CAPTURED or verification.used_at:
        return FaceApiError("Verification link has already been used.")

    if qr_uid:
        try:
            parsed_qr_uid = uuid.UUID(str(qr_uid))
        except (TypeError, ValueError, AttributeError):
            return FaceApiError("QR code is invalid.")
        if verification.qr_uid != parsed_qr_uid:
            return FaceApiError("QR code is invalid.")
        if verification.qr_expires_at and verification.qr_expires_at <= now:
            return FaceApiError("QR code has expired.")

    if verification.expires_at <= now:
        return FaceApiError("Verification link has expired.")
    return FaceApiError("Verification link is invalid.")


def _mark_qr_opened(verification):
    """Start the five-minute QR window on the first QR-link request."""
    with db_transaction.atomic():
        locked_verification = VerificationRequest.objects.select_for_update().get(pk=verification.pk)
        if not locked_verification.qr_opened_at or not locked_verification.qr_expires_at:
            opened_at = timezone.now()
            locked_verification.qr_opened_at = opened_at
            locked_verification.qr_expires_at = min(
                opened_at + QR_LIFETIME,
                locked_verification.expires_at,
            )
            locked_verification.save(update_fields=["qr_opened_at", "qr_expires_at"])
            logger.info(
                "verification_qr_opened transaction_id=%s qr_uid=%s qr_expires_at=%s",
                locked_verification.transaction.transaction_id,
                locked_verification.qr_uid,
                locked_verification.qr_expires_at.isoformat(),
            )
        verification.qr_opened_at = locked_verification.qr_opened_at
        verification.qr_expires_at = locked_verification.qr_expires_at


def _qr_journey_active(verification, now=None):
    now = now or timezone.now()
    return bool(
        verification.transaction
        and verification.transaction.status == IPVTransaction.INITIATED
        and verification.qr_opened_at
        and verification.qr_expires_at
        and verification.qr_expires_at > now
    )


def generate_verification_qr(transaction_id, verification_origin):
    parsed_origin = urlparse(str(verification_origin or "").strip())
    if parsed_origin.scheme not in {"http", "https"} or not parsed_origin.netloc:
        raise FaceApiError("The verification frontend URL is invalid.")

    with db_transaction.atomic():
        verification = _verification_request_queryset(transaction_id).select_for_update().first()
        if not verification:
            raise _verification_status_error(transaction_id)
        verification.qr_uid = uuid.uuid4()
        verification.qr_opened_at = None
        verification.qr_expires_at = None
        verification.save(update_fields=["qr_uid", "qr_opened_at", "qr_expires_at"])

    query = urlencode({"hash": transaction_id, "qr_uid": str(verification.qr_uid)})
    target = urlunparse(parsed_origin._replace(query=query, fragment=""))
    logger.info(
        "verification_qr_generated transaction_id=%s qr_uid=%s qr_expires_at=%s",
        transaction_id,
        verification.qr_uid,
        "starts_on_qr_open",
    )
    return {
        "transaction_id": transaction_id,
        "qr_uid": str(verification.qr_uid),
        "url": target,
        "expires_at": None,
    }


def verification_session(transaction_id, qr_uid=None):
    verification = _verification_request_queryset(transaction_id, qr_uid).first()
    if not verification:
        raise _verification_status_error(transaction_id, qr_uid)
    if qr_uid:
        _mark_qr_opened(verification)

    credential = verification.credential
    request_settings = _saved_request_settings(verification.transaction, credential)
    session_credit_types = _credit_types_for_mode(
        request_settings["capture_image"],
        request_settings["capture_video"],
    )
    remaining_credits = _remaining_credit_value(
        _check_credit_availability(verification.company_id, session_credit_types),
        session_credit_types,
    )
    logger.info(
        "verification_session_settings_loaded transaction_id=%s check_location=%s capture_image=%s capture_video=%s remaining_credits=%s",
        transaction_id,
        request_settings["check_location"],
        request_settings["capture_image"],
        request_settings["capture_video"],
        remaining_credits,
    )
    return {
        "transaction_id": verification.transaction.transaction_id,
        "status": verification.transaction.status,
        "expires_at": verification.expires_at.isoformat(),
        "capture_image": request_settings["capture_image"],
        "capture_video": request_settings["capture_video"],
        "verification_type": request_settings["credit_type"],
        "remaining_credits": remaining_credits,
        "video_time": request_settings["video_time"],
        "auto_capture": request_settings["auto_capture"],
        "video_with_auto_capture": request_settings["video_with_auto_capture"],
        "check_location": request_settings["check_location"],
        "mail_alert": request_settings["mail_alert"],
        "send_mail_notification": request_settings["mail_alert"],
        "location_to_check": request_settings["location_to_check"],
        "capture_policy": request_settings["capture_policy"],
        "nakedness_detection": request_settings["nakedness_detection"],
        "gender_check": request_settings["gender_check"],
        "age_check": request_settings["age_check"],
        "qr_journey_active": _qr_journey_active(verification),
        "qr_expires_at": verification.qr_expires_at.isoformat() if verification.qr_expires_at else None,
    }


def transaction_information(transaction_id, qr_uid=None):
    verification = _verification_request_queryset(transaction_id, qr_uid).first()
    if not verification:
        raise _verification_status_error(transaction_id, qr_uid)
    if qr_uid:
        _mark_qr_opened(verification)

    transaction = verification.transaction
    request_settings = _saved_request_settings(transaction, verification.credential)
    session_credit_types = _credit_types_for_mode(
        request_settings["capture_image"],
        request_settings["capture_video"],
    )
    remaining_credits = _remaining_credit_value(
        _check_credit_availability(verification.company_id, session_credit_types),
        session_credit_types,
    )
    logger.info(
        "transaction_information_loaded transaction_id=%s status=%s verification_type=%s remaining_credits=%s",
        transaction_id,
        transaction.status,
        request_settings["credit_type"],
        remaining_credits,
    )
    capture_validation = ((transaction.raw_data or {}).get("capture") or {}).get("validation") or {}
    gender_check_result = {
        asset_type: result["gender_check"]
        for asset_type, result in capture_validation.items()
        if isinstance(result, dict) and result.get("gender_check")
    }
    age_result = {
        asset_type: result["age_check"]
        for asset_type, result in capture_validation.items()
        if isinstance(result, dict) and result.get("age_check")
    }
    return {
        "transaction_id": transaction.transaction_id,
        "status": transaction.status,
        "expires_at": verification.expires_at.isoformat(),
        "created_at": transaction.created_at.isoformat(),
        "updated_at": transaction.updated_at.isoformat(),
        "capture_image": request_settings["capture_image"],
        "capture_video": request_settings["capture_video"],
        "verification_type": request_settings["credit_type"],
        "remaining_credits": remaining_credits,
        "video_time": request_settings["video_time"],
        "auto_capture": request_settings["auto_capture"],
        "video_with_auto_capture": request_settings["video_with_auto_capture"],
        "check_location": request_settings["check_location"],
        "mail_alert": request_settings["mail_alert"],
        "send_mail_notification": request_settings["mail_alert"],
        "capture_policy": request_settings["capture_policy"],
        "nakedness_detection": request_settings["nakedness_detection"],
        "gender_check": request_settings["gender_check"],
        "gender_check_result": gender_check_result or None,
        "age_check": request_settings["age_check"],
        "age_result": age_result or None,
        "qr_journey_active": _qr_journey_active(verification),
        "qr_expires_at": verification.qr_expires_at.isoformat() if verification.qr_expires_at else None,
    }


def verification_redirect(transaction_id, verification_origin):
    transaction = IPVTransaction.objects.select_related("credential").filter(
        transaction_id=transaction_id,
    ).first()
    if not transaction or not transaction.credential:
        raise FaceApiError("Verification transaction was not found.")

    request_settings = _saved_request_settings(transaction, transaction.credential)
    target = request_settings["redirect_url"] or (
        f"{verification_origin.rstrip('/')}/verification-result"
    )
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise FaceApiError("The configured redirect URL is invalid.")

    query = parse_qsl(parsed.query, keep_blank_values=True)
    query.extend([
        ("transaction_id", transaction.transaction_id),
        ("status", transaction.status),
        ("success", "true" if transaction.status == IPVTransaction.CAPTURED else "false"),
        ("verification_type", request_settings["credit_type"] or "verification"),
    ])
    return urlunparse(parsed._replace(query=urlencode(query)))


def _capture_content_type(upload):
    return str(getattr(upload, "content_type", "") or "").split(";", 1)[0].strip().lower()


def _validate_capture_upload(upload, asset_type):
    if not upload:
        raise FaceApiError(f"A {asset_type} capture is required for this credential.")
    max_size = 50 * 1024 * 1024 if asset_type == MediaAsset.VIDEO else 10 * 1024 * 1024
    if upload.size > max_size:
        raise FaceApiError(f"The {asset_type} capture file is too large.")
    valid_types = {
        MediaAsset.IMAGE: {"image/jpeg", "image/png", "image/webp"},
        MediaAsset.VIDEO: {"video/webm", "video/mp4", "video/quicktime"},
    }
    if _capture_content_type(upload) not in valid_types[asset_type]:
        raise FaceApiError(f"Unsupported {asset_type} capture file type.")
    if not hasattr(upload, "read") or not hasattr(upload, "seek"):
        raise FaceApiError(f"The {asset_type} capture file is invalid.")
    current_position = upload.tell() if hasattr(upload, "tell") else 0
    header = upload.read(16)
    upload.seek(current_position)
    is_jpeg = header.startswith(b"\xff\xd8\xff")
    is_png = header.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    is_webm = header.startswith(b"\x1a\x45\xdf\xa3")
    is_mp4 = len(header) >= 8 and header[4:8] == b"ftyp"
    valid_signature = (is_jpeg or is_png or is_webp) if asset_type == MediaAsset.IMAGE else (is_webm or is_mp4)
    if not valid_signature:
        raise FaceApiError(f"The {asset_type} capture contents are not a valid {asset_type} file.")


def _capture_extension(upload, asset_type):
    content_type = _capture_content_type(upload)
    extensions = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "video/webm": ".webm",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
    }
    return extensions.get(content_type, ".webm" if asset_type == MediaAsset.VIDEO else ".jpg")


def _validate_capture_asset(
    upload,
    asset_type,
    request_settings,
    transaction_id,
    label,
    *,
    liveness_required=True,
):
    """Run every enabled backend validation against one submitted asset."""
    results = {}
    # Only JSON metrics go into results. Pixels stay local to this asset.
    frames = []
    checks = request_settings["capture_policy"]["checks"]
    enabled_checks = {
        **{name: bool(value) for name, value in checks.items()},
        "nakedness_detection": bool(request_settings["nakedness_detection"]),
        "gender_check": bool(request_settings["gender_check"]),
        "age_check": bool(request_settings["age_check"]),
    }
    logger.debug(
        "verification_capture_asset_validation_started transaction_id=%s asset=%s "
        "liveness_required=%s enabled_checks=%s",
        transaction_id,
        label,
        liveness_required,
        enabled_checks,
    )
    upload.seek(0)

    try:
        verify_checks = (
            verify_image_capture_checks_upload if asset_type == MediaAsset.IMAGE
            else verify_video_capture_checks_upload
        )
        results["capture_checks"] = verify_checks(
            upload, request_settings["capture_policy"], sampled_frames=frames,
        )
    except CaptureChecksError as error:
        logger.exception("verification_capture_checks_failed transaction_id=%s asset=%s", transaction_id, label)
        raise FaceApiError(str(error)) from error
    finally:
        upload.seek(0)

    capture_checks = results["capture_checks"]
    if asset_type == MediaAsset.IMAGE:
        image_metrics = (capture_checks.get("metrics") or [{}])[0] or {}
        logger.debug(
            "verification_image_expression_checks_completed transaction_id=%s "
            "eyes_open_enabled=%s eye_aspect_ratio=%s open_mouth_enabled=%s "
            "mouth_aspect_ratio=%s failures=%s",
            transaction_id,
            bool(checks.get("eyes_open_strict")),
            image_metrics.get("eye_aspect_ratio"),
            bool(checks.get("open_mouth")),
            image_metrics.get("mouth_aspect_ratio"),
            capture_checks["failures"],
        )
    else:
        video_metrics = capture_checks.get("metrics") or []
        logger.debug(
            "verification_video_expression_checks_completed transaction_id=%s "
            "eyes_open_enabled=%s open_mouth_enabled=%s frames=%s "
            "eyes_open_frames=%s eyes_open_failed_frames=%s failed_frames=%s failures=%s",
            transaction_id,
            bool(checks.get("eyes_open_strict")),
            bool(checks.get("open_mouth")),
            len(video_metrics),
            capture_checks.get("eyes_open_frames_checked", 0),
            capture_checks.get("eyes_open_failed_frames", 0),
            capture_checks.get("failed_frames", {}),
            capture_checks["failures"],
        )
    logger.info(
        "verification_capture_checks_completed transaction_id=%s asset=%s engine=%s frames=%s "
        "passed_frames=%s eyes_open_frames=%s eyes_open_failed_frames=%s failures=%s",
        transaction_id,
        label,
        capture_checks["engine"],
        capture_checks["frames_checked"],
        capture_checks["passed_frames"],
        capture_checks.get("eyes_open_frames_checked", 0),
        capture_checks.get("eyes_open_failed_frames", 0),
        capture_checks["failures"],
    )
    if capture_checks["failures"]:
        raise FaceApiError(capture_checks["message"])

    frame_args = {"image_frame": frames[0]} if asset_type == MediaAsset.IMAGE else {"video_frames": frames}
    face_boxes = [metric.get("face_box") for metric in capture_checks.get("metrics", [])]

    if request_settings["nakedness_detection"]:
        try:
            results["nakedness_detection"] = verify_nakedness_upload(upload, asset_type, **frame_args)
        except NakednessDetectionError as error:
            logger.exception("verification_nakedness_detection_failed transaction_id=%s asset=%s", transaction_id, label)
            raise FaceApiError(str(error)) from error
        finally:
            upload.seek(0)
        nakedness_result = results["nakedness_detection"]
        logger.info(
            "verification_nakedness_checked transaction_id=%s asset=%s engine=%s frames=%s "
            "unsafe_frames=%s is_naked=%s detections=%s",
            transaction_id,
            label,
            nakedness_result["engine"],
            nakedness_result["frames_checked"],
            nakedness_result["unsafe_frames"],
            nakedness_result["is_naked"],
            [
                {"class": item["class"], "score": item["score"]}
                for item in nakedness_result.get("detections", [])
            ],
        )
        if nakedness_result["is_naked"]:
            raise FaceApiError("Nakedness detected. Please ensure the capture is appropriate and try again.")

    if checks.get("spoofing"):
        try:
            results["anti_spoofing"] = verify_upload(upload, asset_type, **frame_args)
        except LivenessError as error:
            logger.exception("verification_liveness_failed transaction_id=%s asset=%s", transaction_id, label)
            raise FaceApiError(str(error)) from error
        finally:
            upload.seek(0)
        liveness_result = results["anti_spoofing"]
        logger.info(
            "verification_liveness_checked transaction_id=%s asset=%s engine=%s frames=%s "
            "real_frames=%s is_real=%s score=%s enforced=%s",
            transaction_id,
            label,
            liveness_result["engine"],
            liveness_result["frames_checked"],
            liveness_result["real_frames"],
            liveness_result["is_real"],
            liveness_result.get("score"),
            liveness_required,
        )
        if not liveness_result["is_real"] and liveness_required:
            raise FaceApiError("Spoof detected. Please use a live face and try again.")
        if not liveness_result["is_real"]:
            logger.warning(
                "verification_liveness_image_deferred transaction_id=%s asset=%s "
                "reason=paired_video_is_authoritative score=%s",
                transaction_id,
                label,
                liveness_result.get("score"),
            )

    if checks.get("face_mask"):
        try:
            results["mask_detection"] = verify_mask_upload(
                upload, asset_type, face_boxes=face_boxes, **frame_args,
            )
        except MaskDetectionError as error:
            logger.exception("verification_mask_detection_failed transaction_id=%s asset=%s", transaction_id, label)
            raise FaceApiError(str(error)) from error
        finally:
            upload.seek(0)
        mask_result = results["mask_detection"]
        logger.info(
            "verification_mask_checked transaction_id=%s asset=%s engine=%s frames=%s masked_frames=%s is_mask=%s label=%s probability=%.4f",
            transaction_id,
            label,
            mask_result["engine"],
            mask_result["frames_checked"],
            mask_result["masked_frames"],
            mask_result["is_mask"],
            mask_result["label"],
            mask_result["probability"],
        )
        if mask_result["is_mask"]:
            raise FaceApiError("Face mask detected. Please remove your face mask and keep your full face visible.")

    if checks.get("glasses_detection"):
        try:
            results["glasses_detection"] = verify_glasses_upload(
                upload, asset_type, face_boxes=face_boxes, **frame_args,
            )
        except GlassesDetectionError as error:
            logger.exception("verification_glasses_detection_failed transaction_id=%s asset=%s", transaction_id, label)
            raise FaceApiError(str(error)) from error
        finally:
            upload.seek(0)
        glasses_result = results["glasses_detection"]
        logger.info(
            "verification_glasses_checked transaction_id=%s asset=%s engine=%s frames=%s "
            "detected_frames=%s required_frames=%s probability=%.4f threshold=%.2f is_glasses=%s",
            transaction_id,
            label,
            glasses_result["engine"],
            glasses_result["frames_checked"],
            glasses_result["detected_frames"],
            glasses_result["required_frames"],
            glasses_result["probability"],
            glasses_result["threshold"],
            glasses_result["is_glasses"],
        )
        if glasses_result["is_glasses"]:
            raise FaceApiError("Glasses detected. Please remove your glasses and try again.")

    if request_settings["gender_check"]:
        try:
            results["gender_check"] = verify_gender_check_upload(upload, asset_type, **frame_args)
        except GenderCheckError as error:
            logger.exception("verification_gender_check_failed transaction_id=%s asset=%s", transaction_id, label)
            raise FaceApiError(str(error)) from error
        finally:
            upload.seek(0)
        gender_result = results["gender_check"]
        logger.info(
            "verification_gender_check_completed transaction_id=%s asset=%s engine=%s gender=%s confidence=%.2f frames=%s detected_frames=%s",
            transaction_id,
            label,
            gender_result["engine"],
            gender_result["gender"],
            gender_result["confidence"],
            gender_result["frames_checked"],
            gender_result["detected_frames"],
        )

    if request_settings["age_check"]:
        try:
            results["age_check"] = verify_age_check_upload(upload, asset_type, **frame_args)
        except AgeCheckError as error:
            logger.exception("verification_age_check_failed transaction_id=%s asset=%s", transaction_id, label)
            raise FaceApiError(str(error)) from error
        finally:
            upload.seek(0)
        age_result = results["age_check"]
        logger.info(
            "verification_age_check_completed transaction_id=%s asset=%s engine=%s estimated_age=%s frames=%s detected_frames=%s",
            transaction_id,
            label,
            age_result["engine"],
            age_result["estimated_age"],
            age_result["frames_checked"],
            age_result["detected_frames"],
        )

    upload.seek(0)
    logger.debug(
        "verification_capture_asset_validation_finished transaction_id=%s asset=%s enabled_checks=%s validated_checks=%s",
        transaction_id,
        label,
        enabled_checks,
        sorted(results),
    )
    return results


def capture_verification(
    transaction_id,
    upload=None,
    asset_type=None,
    latitude=None,
    longitude=None,
    client_checks=None,
    location=None,
    source=None,
    image_upload=None,
    video_upload=None,
    qr_uid=None,
):
    if image_upload is None and video_upload is None and upload is not None:
        if asset_type not in {MediaAsset.IMAGE, MediaAsset.VIDEO}:
            raise FaceApiError("Unsupported capture type.")
        image_upload = upload if asset_type == MediaAsset.IMAGE else None
        video_upload = upload if asset_type == MediaAsset.VIDEO else None
    if image_upload is None and video_upload is None:
        raise FaceApiError("A capture file is required.")
    if latitude is not None and not -90 <= float(latitude) <= 90:
        raise FaceApiError("Latitude must be between -90 and 90.")
    if longitude is not None and not -180 <= float(longitude) <= 180:
        raise FaceApiError("Longitude must be between -180 and 180.")
    location = str(location or "").strip()[:160]
    source = str(source or "").strip()[:40]

    preflight = _verification_request_queryset(transaction_id, qr_uid).first()
    if not preflight:
        raise _verification_status_error(transaction_id, qr_uid)
    preflight_settings = _saved_request_settings(preflight.transaction, preflight.credential)
    expected_image = preflight_settings["capture_image"]
    expected_video = preflight_settings["capture_video"]
    _validate_capture_modes(expected_image, expected_video)
    if expected_image != bool(image_upload) or expected_video != bool(video_upload):
        if expected_image and expected_video:
            raise FaceApiError("Both image and video captures are required for this credential.")
        expected_type = MediaAsset.VIDEO if expected_video else MediaAsset.IMAGE
        raise FaceApiError(f"A {expected_type} capture is required for this credential.")
    if image_upload:
        _validate_capture_upload(image_upload, MediaAsset.IMAGE)
    if video_upload:
        _validate_capture_upload(video_upload, MediaAsset.VIDEO)
    if preflight_settings["check_location"] and (latitude is None or longitude is None):
        raise FaceApiError("Location access is required for this verification.")

    logger.debug(
        "verification_capture_checks_started transaction_id=%s image=%s video=%s",
        transaction_id,
        bool(image_upload),
        bool(video_upload),
    )

    validation_results = {}
    if image_upload:
        logger.info(
            "verification_capture_asset_received transaction_id=%s asset=image backend_checks=enabled",
            transaction_id,
        )
        validation_results[MediaAsset.IMAGE] = _validate_capture_asset(
            image_upload,
            MediaAsset.IMAGE,
            preflight_settings,
            transaction_id,
            "image",
            liveness_required=not (image_upload and video_upload),
        )
    if video_upload:
        logger.info(
            "verification_capture_asset_received transaction_id=%s asset=video backend_checks=enabled",
            transaction_id,
        )
        validation_results[MediaAsset.VIDEO] = _validate_capture_asset(
            video_upload,
            MediaAsset.VIDEO,
            preflight_settings,
            transaction_id,
            "video",
            liveness_required=True,
        )

    saved_keys = []
    try:
        with db_transaction.atomic():
            verification = _verification_request_queryset(transaction_id, qr_uid).select_for_update().first()
            if not verification:
                raise _verification_status_error(transaction_id, qr_uid)
            request_settings = _saved_request_settings(verification.transaction, verification.credential)
            expected_image = request_settings["capture_image"]
            expected_video = request_settings["capture_video"]
            _validate_capture_modes(expected_image, expected_video)
            if expected_image != bool(image_upload) or expected_video != bool(video_upload):
                raise FaceApiError("The submitted capture files do not match the verification settings.")
            if request_settings["check_location"] and (latitude is None or longitude is None):
                raise FaceApiError("Location access is required for this verification.")

            image_url = ""
            video_url = ""
            image_key = None
            video_key = None
            if image_upload:
                image_key = default_storage.save(
                    f"verification/{verification.company_id}/{transaction_id}/{uuid.uuid4().hex}{_capture_extension(image_upload, MediaAsset.IMAGE)}",
                    image_upload,
                )
                saved_keys.append(image_key)
                image_url = default_storage.url(image_key)
            if video_upload:
                video_key = default_storage.save(
                    f"verification/{verification.company_id}/{transaction_id}/{uuid.uuid4().hex}{_capture_extension(video_upload, MediaAsset.VIDEO)}",
                    video_upload,
                )
                saved_keys.append(video_key)
                video_url = default_storage.url(video_key)

            capture_credit_types = _credit_types_for_mode(expected_image, expected_video)
            consumed_balances = _consume_credits(
                verification.company_id,
                capture_credit_types,
                transaction=verification.transaction,
                reason="capture_successful",
                metadata={"verification_type": request_settings["credit_type"]},
            )

            now = timezone.now()
            capture_type = "image_and_video" if image_upload and video_upload else (MediaAsset.VIDEO if video_upload else MediaAsset.IMAGE)
            raw_data = dict(verification.transaction.raw_data or {})
            raw_data["capture"] = {
                "type": capture_type,
                "captured_at": now.isoformat(),
                "content_types": {
                    "image": _capture_content_type(image_upload) if image_upload else None,
                    "video": _capture_content_type(video_upload) if video_upload else None,
                },
            }
            if location:
                raw_data["capture"]["location"] = location
            if source:
                raw_data["capture"]["source"] = source
            if isinstance(client_checks, dict):
                raw_data["capture"]["client_checks"] = client_checks
            raw_data["capture"]["validation"] = validation_results
            item = verification.transaction
            item.status = IPVTransaction.CAPTURED
            item.image_url = image_url
            item.video_url = video_url
            item.raw_data = raw_data
            if latitude is not None:
                item.latitude = latitude
            if longitude is not None:
                item.longitude = longitude
            if location:
                item.location = location
            item.save(update_fields=["status", "image_url", "video_url", "raw_data", "latitude", "longitude", "location", "updated_at"])
            if image_key:
                MediaAsset.objects.create(transaction=item, asset_type=MediaAsset.IMAGE, url=image_url, storage_key=image_key)
            if video_key:
                MediaAsset.objects.create(transaction=item, asset_type=MediaAsset.VIDEO, url=video_url, storage_key=video_key)
            verification.used_at = now
            verification.save(update_fields=["used_at"])
    except Exception:
        for saved_key in saved_keys:
            default_storage.delete(saved_key)
        raise

    logger.info(
        "verification_capture_saved transaction_id=%s company_id=%s image_saved=%s video_saved=%s",
        transaction_id,
        verification.company_id,
        bool(image_url),
        bool(video_url),
    )
    remaining_credits = _remaining_credit_value(consumed_balances, capture_credit_types)
    gender_check = {
        asset_type: result.get("gender_check")
        for asset_type, result in validation_results.items()
        if result.get("gender_check")
    }
    age_result = {
        asset_type: result.get("age_check")
        for asset_type, result in validation_results.items()
        if result.get("age_check")
    }
    return {
        "transaction_id": transaction_id,
        "status": IPVTransaction.CAPTURED,
        "media_type": capture_type,
        "image_url": image_url or None,
        "video_url": video_url or None,
        "gender_check": gender_check or None,
        "age_result": age_result or None,
        "remaining_credits": remaining_credits,
    }


def generate_export_token(client_id, client_secret, transaction_id=""):
    credential = _credential_for_client(client_id, client_secret)
    if transaction_id and not credential.company.transactions.filter(
        transaction_id=transaction_id,
        credential=credential,
    ).exists():
        raise FaceApiError("Transaction not found for these credentials.")
    token, payload = _create_service_token(credential, "export", transaction_id)
    return {
        "token": token,
        "access_token": token,
        "token_type": "Bearer",
        "expires_in": TOKEN_LIFETIME_SECONDS,
        "purpose": payload["purpose"],
    }


def export_data(token, payload=None):
    credential, token_payload = _decode_service_token(token, "export")
    transaction_id = token_payload.get("transaction_id") or (payload or {}).get("transaction_id", "")
    queryset = credential.company.transactions.filter(credential=credential)
    if transaction_id:
        queryset = queryset.filter(transaction_id=transaction_id)
    items = list(queryset)
    logger.info(
        "verification_data_exported company_id=%s credential_id=%s transaction_count=%s",
        credential.company_id,
        credential.credential_id,
        len(items),
    )
    return {
        "transactions": [
            {
                "transaction_id": item.transaction_id,
                "status": item.status,
                "latitude": str(item.latitude) if item.latitude is not None else None,
                "longitude": str(item.longitude) if item.longitude is not None else None,
                "location": item.location,
                "image_url": item.image_url,
                "video_url": item.video_url,
                "raw_data": item.raw_data,
                "created_at": item.created_at.isoformat(),
            }
            for item in items
        ],
        "count": len(items),
    }
