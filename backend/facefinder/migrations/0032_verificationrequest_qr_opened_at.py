from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0031_verificationrequest_qr_fields"),
    ]

    operations = [
        migrations.AddField(
            model_name="verificationrequest",
            name="qr_opened_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
    ]
