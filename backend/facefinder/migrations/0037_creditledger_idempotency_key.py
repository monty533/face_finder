from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0036_credential_age_check"),
    ]

    operations = [
        migrations.AddField(
            model_name="creditledger",
            name="idempotency_key",
            field=models.CharField(blank=True, max_length=200, null=True, unique=True),
        ),
    ]
