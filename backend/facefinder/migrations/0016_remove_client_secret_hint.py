from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0015_normalize_company_usernames"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="credential",
            name="client_secret_hint",
        ),
    ]
