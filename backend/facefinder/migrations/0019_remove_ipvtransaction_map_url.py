from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0018_alter_companymember_role"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="ipvtransaction",
            name="map_url",
        ),
    ]
