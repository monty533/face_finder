from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("facefinder", "0002_company_owner_and_dynamic_slug")]

    operations = [
        migrations.AlterField(
            model_name="company",
            name="credits",
            field=models.PositiveIntegerField(default=0),
        ),
    ]

