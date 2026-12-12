from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0032_verificationrequest_qr_opened_at"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="credential",
            name="match_face",
        ),
        migrations.RemoveField(
            model_name="credential",
            name="document_type",
        ),
        migrations.RemoveField(
            model_name="credential",
            name="face_match_percentage",
        ),
        migrations.RemoveField(
            model_name="credential",
            name="image_to_be_match",
        ),
    ]
