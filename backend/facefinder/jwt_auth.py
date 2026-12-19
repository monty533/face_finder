import base64
import binascii
import hashlib
import hmac
import json
import logging
import time
import uuid
from datetime import datetime, timezone as datetime_timezone

# pyrefly: ignore[missing-import]
from django.conf import settings
# pyrefly: ignore[missing-import]
from django.contrib.auth import get_user_model
# pyrefly: ignore[missing-import]
from rest_framework.authentication import BaseAuthentication, get_authorization_header
# pyrefly: ignore[missing-import]
from rest_framework.exceptions import AuthenticationFailed

from .models import RevokedJWT


logger = logging.getLogger(__name__)


class JWTError(Exception):
    pass


def _base64url_encode(value):
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _base64url_decode(value):
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _sign(message):
    return _base64url_encode(hmac.new(settings.SECRET_KEY.encode(), message.encode(), hashlib.sha256).digest())


def create_jwt(user, token_type, lifetime_seconds):
    issued_at = int(time.time())
    expires_at = issued_at + lifetime_seconds
    payload = {
        "user_id": user.pk,
        "token_type": token_type,
        "jti": uuid.uuid4().hex,
        "iat": issued_at,
        "exp": expires_at,
    }
    header = {"alg": "HS256", "typ": "JWT"}
    encoded_header = _base64url_encode(json.dumps(header, separators=(",", ":")).encode())
    encoded_payload = _base64url_encode(json.dumps(payload, separators=(",", ":")).encode())
    message = f"{encoded_header}.{encoded_payload}"
    logger.debug("jwt_created user_id=%s token_type=%s expires_at=%s", user.pk, token_type, expires_at)
    return f"{message}.{_sign(message)}", payload


def create_token_pair(user):
    access_token, access_payload = create_jwt(user, "access", settings.JWT_ACCESS_TOKEN_LIFETIME_SECONDS)
    refresh_token, refresh_payload = create_jwt(user, "refresh", settings.JWT_REFRESH_TOKEN_LIFETIME_SECONDS)
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "Bearer",
        "access_expires_in": settings.JWT_ACCESS_TOKEN_LIFETIME_SECONDS,
        "refresh_expires_in": settings.JWT_REFRESH_TOKEN_LIFETIME_SECONDS,
    }, access_payload, refresh_payload


def decode_jwt(token, expected_type=None, allow_revoked=False):
    if not isinstance(token, str):
        raise JWTError("Invalid token.")
    parts = token.split(".")
    if len(parts) != 3:
        raise JWTError("Invalid token.")
    message = f"{parts[0]}.{parts[1]}"
    if not hmac.compare_digest(parts[2], _sign(message)):
        raise JWTError("Invalid token signature.")
    try:
        payload = json.loads(_base64url_decode(parts[1]))
    except (binascii.Error, ValueError, TypeError, json.JSONDecodeError):
        raise JWTError("Invalid token payload.")
    if expected_type and payload.get("token_type") != expected_type:
        raise JWTError("Invalid token type.")
    if not payload.get("jti") or not payload.get("user_id"):
        raise JWTError("Invalid token claims.")
    try:
        expires_at = int(payload.get("exp", 0))
    except (TypeError, ValueError):
        raise JWTError("Invalid token expiry.")
    if expires_at <= int(time.time()):
        raise JWTError("Token has expired.")
    if not allow_revoked and RevokedJWT.objects.filter(token_id=payload["jti"]).exists():
        raise JWTError("Token has been revoked.")
    return payload


def revoke_jwt(payload, user=None):
    if not payload or not payload.get("jti") or not payload.get("exp"):
        return
    user = user or get_user_model().objects.filter(pk=payload.get("user_id")).first()
    if not user:
        return
    _, created = RevokedJWT.objects.get_or_create(
        token_id=payload["jti"],
        defaults={
            "user": user,
            "token_type": payload.get("token_type", "unknown"),
            "expires_at": datetime.fromtimestamp(int(payload["exp"]), tz=datetime_timezone.utc),
        },
    )
    if created:
        logger.info("jwt_revoked user_id=%s token_type=%s", user.pk, payload.get("token_type", "unknown"))


class JWTAuthentication(BaseAuthentication):
    keyword = b"bearer"

    def authenticate(self, request):
        parts = get_authorization_header(request).split()
        if not parts:
            return None
        if len(parts) != 2 or parts[0].lower() != self.keyword:
            logger.warning("jwt_authentication_failed reason=invalid_authorization_header")
            raise AuthenticationFailed("Authorization header must use Bearer token authentication.")
        try:
            payload = decode_jwt(parts[1].decode("utf-8"), expected_type="access")
        except (JWTError, UnicodeDecodeError) as error:
            logger.warning("jwt_authentication_failed reason=%s", str(error))
            raise AuthenticationFailed(str(error))
        user = get_user_model().objects.filter(pk=payload["user_id"], is_active=True).first()
        if not user:
            logger.warning("jwt_authentication_failed reason=inactive_or_missing_user user_id=%s", payload["user_id"])
            raise AuthenticationFailed("User account is inactive or unavailable.")
        logger.debug("jwt_authenticated user_id=%s", user.pk)
        return user, payload
