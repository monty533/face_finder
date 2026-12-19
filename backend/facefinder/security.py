import base64
import hashlib
import logging

# pyrefly: ignore[missing-import]
from django.conf import settings


logger = logging.getLogger(__name__)


def _fernet():
    # pyrefly: ignore[missing-import]
    from cryptography.fernet import Fernet

    configured_key = getattr(settings, "CREDENTIAL_ENCRYPTION_KEY", "")
    if configured_key:
        key = configured_key.encode()
    else:
        key = base64.urlsafe_b64encode(hashlib.sha256(settings.SECRET_KEY.encode()).digest())
    return Fernet(key)


def encrypt_client_secret(value):
    try:
        return _fernet().encrypt(value.encode()).decode()
    except Exception:
        logger.exception("client_secret_encryption_failed")
        raise


def decrypt_client_secret(value):
    try:
        return _fernet().decrypt(value.encode()).decode()
    except Exception:
        logger.exception("client_secret_decryption_failed")
        raise
