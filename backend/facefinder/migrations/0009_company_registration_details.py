from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0008_rename_company_fields"),
    ]

    operations = [
        migrations.AddField(
            model_name="company",
            name="password",
            field=models.CharField(blank=True, max_length=128, null=True),
        ),
        migrations.AddField(
            model_name="company",
            name="first_name",
            field=models.CharField(blank=True, max_length=80, null=True),
        ),
        migrations.AddField(
            model_name="company",
            name="last_name",
            field=models.CharField(blank=True, max_length=80, null=True),
        ),
        migrations.AddField(
            model_name="company",
            name="phone",
            field=models.CharField(blank=True, max_length=20, null=True),
        ),
    ]
