from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0034_credential_gender_detection"),
    ]

    operations = [
        migrations.RenameField(
            model_name="credential",
            old_name="gender_detection",
            new_name="gender_check",
        ),
    ]
