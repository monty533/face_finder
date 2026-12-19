import uuid

from django.conf import settings
from django.db import models


def normalize_location_policy(value):
    source = value if isinstance(value, dict) else {}

    def values(key):
        raw = source.get(key, [])
        if isinstance(raw, str):
            raw = raw.split(",")
        if not isinstance(raw, (list, tuple)):
            return []
        result = []
        for item in raw:
            item = str(item).strip()
            if item and item not in result:
                result.append(item)
        return result[:100]

    return {"include": values("include"), "exclude": values("exclude")}


class Company(models.Model):
    company_id = models.AutoField(primary_key=True)
    company_name = models.CharField(max_length=160, unique=True)
    company_email = models.EmailField(max_length=254, unique=True, blank=True, null=True)
    slug = models.SlugField(max_length=180, unique=True)
    face_verification_credits = models.PositiveIntegerField(default=0)
    video_verification_credits = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "company_details"

    def __str__(self):
        return self.company_name


class CompanyMember(models.Model):
    OWNER = "owner"
    ADMIN = "admin"
    VIEWER = "viewer"
    ROLE_CHOICES = (
        (OWNER, "Owner"),
        (ADMIN, "Admin"),
        (VIEWER, "Viewer"),
    )

    member_id = models.AutoField(primary_key=True)
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="members")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="company_memberships")
    first_name = models.CharField(max_length=80)
    last_name = models.CharField(max_length=80)
    phone = models.CharField(max_length=20, blank=True)
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default=VIEWER)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("company", "user"), name="unique_company_member"),
        ]
        ordering = ["first_name", "last_name"]

    @property
    def email(self):
        return self.user.email


class Credential(models.Model):
    credential_id = models.AutoField(primary_key=True)
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="credentials")
    client_id = models.CharField(max_length=160, unique=True)
    client_secret_encrypted = models.TextField()
    capture_image = models.BooleanField(default=True)
    capture_video = models.BooleanField(default=False)
    auto_capture = models.BooleanField(default=False)
    check_location = models.BooleanField(default=False)
    check_spoofing = models.BooleanField(default=False)
    glasses_detection = models.BooleanField(default=False)
    eyes_open_strict = models.BooleanField(default=False)
    open_mouth = models.BooleanField(default=False)
    face_center_check = models.BooleanField(default=True)
    multiple_faces = models.BooleanField(default=True)
    hand_on_face = models.BooleanField(default=True)
    face_brightness = models.BooleanField(default=True)
    is_face_upside_down = models.BooleanField(default=True)
    face_mask = models.BooleanField(default=False)
    nakedness_detection = models.BooleanField(default=False)
    gender_check = models.BooleanField(default=False)
    age_check = models.BooleanField(default=False)
    mail_alert = models.BooleanField(default=False)
    enable_webhook = models.BooleanField(default=False)
    location_to_check = models.JSONField(default=dict, blank=True)
    video_time = models.PositiveSmallIntegerField(default=10)
    redirect_url = models.URLField(blank=True)
    webhook_url = models.URLField(blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]


class IPVTransaction(models.Model):
    INITIATED = "initiated"
    CAPTURED = "captured"
    FAILED = "failed"
    STATUS_CHOICES = (
        (INITIATED, "Initiated"),
        (CAPTURED, "Captured"),
        (FAILED, "Failed"),
    )

    transaction_pk = models.AutoField(primary_key=True)
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="transactions")
    credential = models.ForeignKey(Credential, on_delete=models.SET_NULL, null=True, blank=True, related_name="transactions")
    transaction_id = models.CharField(max_length=160)
    latitude = models.DecimalField(max_digits=10, decimal_places=7, null=True, blank=True)
    longitude = models.DecimalField(max_digits=10, decimal_places=7, null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=INITIATED)
    location = models.CharField(max_length=160, blank=True)
    image_url = models.URLField(blank=True)
    video_url = models.URLField(blank=True)
    raw_data = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("company", "transaction_id"), name="unique_company_transaction"),
        ]
        indexes = [
            models.Index(fields=["transaction_id"], name="ff_transaction_lookup"),
            models.Index(
                fields=["company", "status", "-created_at", "-transaction_pk"], name="ff_transaction_status_page",
            ),
        ]
        ordering = ["-created_at"]


class MediaAsset(models.Model):
    IMAGE = "image"
    VIDEO = "video"
    TYPE_CHOICES = ((IMAGE, "Image"), (VIDEO, "Video"))

    asset_id = models.AutoField(primary_key=True)
    transaction = models.ForeignKey(IPVTransaction, on_delete=models.CASCADE, related_name="media")
    asset_type = models.CharField(max_length=20, choices=TYPE_CHOICES)
    url = models.URLField(blank=True)
    storage_key = models.CharField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)


class AuditLog(models.Model):
    audit_id = models.BigAutoField(primary_key=True)
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="audit_logs")
    member = models.ForeignKey(CompanyMember, on_delete=models.SET_NULL, null=True, blank=True, related_name="audit_logs")
    action = models.CharField(max_length=160)
    status = models.CharField(max_length=20, default="success")
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["company", "-created_at", "-audit_id"], name="ff_audit_page")]


class VerificationRequest(models.Model):
    request_id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="verification_requests")
    credential = models.ForeignKey(Credential, on_delete=models.CASCADE, related_name="verification_requests")
    transaction = models.ForeignKey(IPVTransaction, on_delete=models.SET_NULL, null=True, blank=True, related_name="verification_requests")
    token_hash = models.CharField(max_length=255, unique=True)
    expires_at = models.DateTimeField()
    qr_uid = models.UUIDField(default=uuid.uuid4, editable=False, unique=True)
    qr_expires_at = models.DateTimeField(null=True, blank=True)
    qr_opened_at = models.DateTimeField(null=True, blank=True)
    used_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)


class RevokedJWT(models.Model):
    token_id = models.CharField(max_length=64, unique=True)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="revoked_jwts")
    token_type = models.CharField(max_length=16)
    expires_at = models.DateTimeField()
    revoked_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(
                fields=("user", "expires_at"),
                name="facefinder_revoke_user_exp",
            )
        ]


class CreditLedger(models.Model):
    FACE = "face"
    VIDEO = "video"
    CREDIT_TYPE_CHOICES = ((FACE, "Face verification"), (VIDEO, "Video verification"))
    RECHARGE = "recharge"
    CONSUME = "consume"
    ACTION_CHOICES = ((RECHARGE, "Recharge"), (CONSUME, "Consume"))

    ledger_id = models.BigAutoField(primary_key=True)
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="credit_ledger")
    credit_type = models.CharField(max_length=16, choices=CREDIT_TYPE_CHOICES)
    action = models.CharField(max_length=16, choices=ACTION_CHOICES)
    amount = models.PositiveIntegerField()
    balance_after = models.PositiveIntegerField()
    transaction = models.ForeignKey("IPVTransaction",on_delete=models.SET_NULL,null=True,blank=True,related_name="credit_entries")
    member = models.ForeignKey(CompanyMember,on_delete=models.SET_NULL,null=True,blank=True,
    related_name="credit_entries")
    metadata = models.JSONField(default=dict, blank=True)
    idempotency_key = models.CharField(max_length=200, unique=True, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["company", "-created_at", "-ledger_id"], name="ff_credit_page")]
