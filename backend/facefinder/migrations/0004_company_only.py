from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("facefinder", "0003_company_zero_credits")]

    operations = [
        migrations.DeleteModel(name="AuditLog"),
        migrations.DeleteModel(name="Credential"),
        migrations.DeleteModel(name="IPVTransaction"),
        migrations.RemoveField(model_name="company", name="owner"),
        migrations.RemoveField(model_name="company", name="plan"),
        migrations.RemoveField(model_name="company", name="credits"),
        migrations.AlterField(model_name="company", name="name", field=models.CharField(max_length=160, unique=True)),
        migrations.AlterField(model_name="company", name="slug", field=models.SlugField(max_length=180, unique=True)),
    ]

