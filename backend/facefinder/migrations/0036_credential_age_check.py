from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0035_rename_gender_detection_to_gender_check"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="age_check",
            field=models.BooleanField(default=False),
        ),
    ]
