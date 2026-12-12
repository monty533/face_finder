from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0029_remove_credential_read_script_fields"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="auto_capture",
            field=models.BooleanField(default=False),
        ),
    ]
