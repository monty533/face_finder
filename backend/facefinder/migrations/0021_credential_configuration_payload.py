from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0020_credential_capture_checks"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="location_to_check",
            field=models.JSONField(blank=True, default=dict),
        ),
        migrations.AddField(
            model_name="credential",
            name="speech_text_match_perc",
            field=models.PositiveSmallIntegerField(default=0),
        ),
        migrations.AddField(
            model_name="credential",
            name="face_match_percentage",
            field=models.PositiveSmallIntegerField(default=0),
        ),
    ]
