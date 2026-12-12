import uuid

import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
        ("facefinder", "0011_alter_company_slug"),
    ]

    operations = [
        migrations.CreateModel(
            name="CompanyMember",
            fields=[
                ("member_id", models.AutoField(primary_key=True, serialize=False)),
                ("first_name", models.CharField(max_length=80)),
                ("last_name", models.CharField(max_length=80)),
                ("phone", models.CharField(blank=True, max_length=20)),
                ("role", models.CharField(choices=[("owner", "Owner"), ("admin", "Admin"), ("agent", "Agent"), ("viewer", "Viewer")], default="agent", max_length=20)),
                ("is_active", models.BooleanField(default=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="members", to="facefinder.company")),
                ("user", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="company_memberships", to=settings.AUTH_USER_MODEL)),
            ],
            options={
                "ordering": ["first_name", "last_name"],
                "constraints": [models.UniqueConstraint(fields=("company", "user"), name="unique_company_member")],
            },
        ),
        migrations.CreateModel(
            name="Credential",
            fields=[
                ("credential_id", models.AutoField(primary_key=True, serialize=False)),
                ("client_id", models.CharField(max_length=160, unique=True)),
                ("client_secret_encrypted", models.TextField()),
                ("client_secret_hint", models.CharField(max_length=32)),
                ("capture_video", models.BooleanField(default=False)),
                ("check_location", models.BooleanField(default=False)),
                ("match_face", models.BooleanField(default=False)),
                ("read_script", models.BooleanField(default=False)),
                ("check_spoofing", models.BooleanField(default=False)),
                ("glasses_detection", models.BooleanField(default=False)),
                ("face_center_check", models.BooleanField(default=False)),
                ("enable_webhook", models.BooleanField(default=False)),
                ("text_script", models.TextField(blank=True)),
                ("video_time", models.PositiveSmallIntegerField(default=10)),
                ("image_to_be_match", models.TextField(blank=True)),
                ("redirect_url", models.URLField(blank=True)),
                ("webhook_url", models.URLField(blank=True)),
                ("is_active", models.BooleanField(default=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="credentials", to="facefinder.company")),
            ],
            options={"ordering": ["-created_at"]},
        ),
        migrations.CreateModel(
            name="IPVTransaction",
            fields=[
                ("transaction_pk", models.AutoField(primary_key=True, serialize=False)),
                ("transaction_id", models.CharField(max_length=160)),
                ("latitude", models.DecimalField(blank=True, decimal_places=7, max_digits=10, null=True)),
                ("longitude", models.DecimalField(blank=True, decimal_places=7, max_digits=10, null=True)),
                ("status", models.CharField(choices=[("initiated", "Initiated"), ("captured", "Captured"), ("failed", "Failed")], default="initiated", max_length=20)),
                ("location", models.CharField(blank=True, max_length=160)),
                ("image_url", models.URLField(blank=True)),
                ("video_url", models.URLField(blank=True)),
                ("map_url", models.URLField(blank=True)),
                ("raw_data", models.JSONField(blank=True, default=dict)),
                ("created_at", models.DateTimeField()),
                ("updated_at", models.DateTimeField(auto_now=True)),
                ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="transactions", to="facefinder.company")),
                ("credential", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="transactions", to="facefinder.credential")),
            ],
            options={
                "ordering": ["-created_at"],
                "constraints": [models.UniqueConstraint(fields=("company", "transaction_id"), name="unique_company_transaction")],
            },
        ),
        migrations.CreateModel(
            name="MediaAsset",
            fields=[
                ("asset_id", models.AutoField(primary_key=True, serialize=False)),
                ("asset_type", models.CharField(choices=[("image", "Image"), ("video", "Video")], max_length=20)),
                ("url", models.URLField(blank=True)),
                ("storage_key", models.CharField(blank=True, max_length=500)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("transaction", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="media", to="facefinder.ipvtransaction")),
            ],
        ),
        migrations.CreateModel(
            name="AuditLog",
            fields=[
                ("audit_id", models.BigAutoField(primary_key=True, serialize=False)),
                ("action", models.CharField(max_length=160)),
                ("status", models.CharField(default="success", max_length=20)),
                ("metadata", models.JSONField(blank=True, default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="audit_logs", to="facefinder.company")),
                ("member", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="audit_logs", to="facefinder.companymember")),
            ],
            options={"ordering": ["-created_at"]},
        ),
        migrations.CreateModel(
            name="VerificationRequest",
            fields=[
                ("request_id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("token_hash", models.CharField(max_length=255, unique=True)),
                ("expires_at", models.DateTimeField()),
                ("used_at", models.DateTimeField(blank=True, null=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="verification_requests", to="facefinder.company")),
                ("credential", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="verification_requests", to="facefinder.credential")),
                ("transaction", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="verification_requests", to="facefinder.ipvtransaction")),
            ],
        ),
    ]
