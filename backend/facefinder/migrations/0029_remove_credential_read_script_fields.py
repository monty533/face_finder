from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0028_company_verification_credits"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="credential",
            name="read_script",
        ),
        migrations.RemoveField(
            model_name="credential",
            name="speech_text_match_perc",
        ),
        migrations.RemoveField(
            model_name="credential",
            name="text_script",
        ),
    ]
