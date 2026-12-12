from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0013_move_company_owner_fields"),
    ]

    operations = [
        migrations.AlterField(
            model_name="company",
            name="company_email",
            field=models.EmailField(blank=True, max_length=254, null=True, unique=True),
        ),
        migrations.AlterField(
            model_name="company",
            name="company_name",
            field=models.CharField(max_length=160, unique=True),
        ),
        migrations.AlterField(
            model_name="company",
            name="slug",
            field=models.SlugField(max_length=180, unique=True),
        ),
    ]
