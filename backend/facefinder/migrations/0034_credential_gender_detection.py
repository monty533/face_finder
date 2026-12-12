from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0033_remove_face_match_configuration"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="gender_detection",
            field=models.BooleanField(default=False),
        ),
    ]
