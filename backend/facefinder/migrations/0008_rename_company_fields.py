from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0007_rename_name_company_company_name"),
    ]

    operations = [
        migrations.RenameField(
            model_name="company",
            old_name="email",
            new_name="company_email",
        ),
        migrations.RenameField(
            model_name="company",
            old_name="id",
            new_name="company_id",
        ),
    ]
