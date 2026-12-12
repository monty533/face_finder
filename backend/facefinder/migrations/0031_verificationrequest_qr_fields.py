import uuid

from django.db import migrations, models


def populate_qr_uids(apps, schema_editor):
    verification_request = apps.get_model("facefinder", "VerificationRequest")
    seen = set()
    for item in verification_request.objects.order_by("request_id").iterator():
        qr_uid = item.qr_uid
        if qr_uid is None or qr_uid in seen:
            qr_uid = uuid.uuid4()
            while qr_uid in seen:
                qr_uid = uuid.uuid4()
            verification_request.objects.filter(request_id=item.request_id).update(qr_uid=qr_uid)
        seen.add(qr_uid)


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0030_credential_auto_capture"),
    ]

    operations = [
        migrations.AddField(
            model_name="verificationrequest",
            name="qr_uid",
            field=models.UUIDField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="verificationrequest",
            name="qr_expires_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.RunPython(populate_qr_uids, migrations.RunPython.noop),
        migrations.AlterField(
            model_name="verificationrequest",
            name="qr_uid",
            field=models.UUIDField(default=uuid.uuid4, editable=False, unique=True),
        ),
    ]
