# pyrefly: ignore[missing-import]
from django.contrib import admin

from .models import AuditLog, Company, CompanyMember, CreditLedger, Credential, IPVTransaction, MediaAsset, VerificationRequest


@admin.register(Company)
class CompanyAdmin(admin.ModelAdmin):
    list_display = ("company_id", "company_name", "company_email", "slug", "face_verification_credits", "video_verification_credits", "created_at")
    search_fields = ("company_name", "company_email", "slug")


@admin.register(CompanyMember)
class CompanyMemberAdmin(admin.ModelAdmin):
    list_display = ("member_id", "company", "email", "first_name", "last_name", "role", "is_active")
    list_filter = ("role", "is_active")
    search_fields = ("company__company_name", "user__email", "first_name", "last_name")


@admin.register(Credential)
class CredentialAdmin(admin.ModelAdmin):
    list_display = ("credential_id", "company", "client_id", "is_active", "created_at")
    list_filter = (
        "is_active", "capture_image", "capture_video", "auto_capture", "check_location", "check_spoofing",
        "glasses_detection", "face_mask", "nakedness_detection", "gender_check", "age_check",
    )
    search_fields = ("company__company_name", "client_id")


@admin.register(IPVTransaction)
class IPVTransactionAdmin(admin.ModelAdmin):
    list_display = ("transaction_pk", "company", "transaction_id", "status", "created_at")
    list_filter = ("status",)
    search_fields = ("company__company_name", "transaction_id")


@admin.register(MediaAsset)
class MediaAssetAdmin(admin.ModelAdmin):
    list_display = ("asset_id", "transaction", "asset_type", "created_at")
    list_filter = ("asset_type",)


@admin.register(AuditLog)
class AuditLogAdmin(admin.ModelAdmin):
    list_display = ("audit_id", "company", "action", "status", "created_at")
    list_filter = ("status",)
    search_fields = ("company__company_name", "action")


@admin.register(VerificationRequest)
class VerificationRequestAdmin(admin.ModelAdmin):
    list_display = ("request_id", "company", "credential", "qr_uid", "qr_expires_at", "qr_opened_at", "expires_at", "used_at")
    search_fields = ("company__company_name", "token_hash")


@admin.register(CreditLedger)
class CreditLedgerAdmin(admin.ModelAdmin):
    list_display = ("ledger_id", "company", "credit_type", "action", "amount", "balance_after", "idempotency_key", "created_at")
    list_filter = ("credit_type", "action")
    search_fields = ("company__company_name", "idempotency_key")
 