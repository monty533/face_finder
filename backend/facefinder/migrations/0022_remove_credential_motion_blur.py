from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0021_credential_configuration_payload"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="credential",
            name="motion_blur",
        ),
    ]
