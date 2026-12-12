from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0022_remove_credential_motion_blur"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="open_mouth",
            field=models.BooleanField(default=False),
        ),
    ]
