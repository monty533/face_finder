from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0004_company_only"),
    ]

    operations = [
        migrations.AlterModelTable(
            name="company",
            table="company_details",
        ),
    ]
