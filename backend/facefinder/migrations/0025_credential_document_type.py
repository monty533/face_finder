from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0024_alter_credential_eyes_open_strict"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="document_type",
            field=models.CharField(blank=True, default="", max_length=20),
        ),
    ]
