from django.contrib.auth.hashers import make_password
from django.db import migrations


def move_legacy_owner_data(apps, schema_editor):
    Company = apps.get_model("facefinder", "Company")
    CompanyMember = apps.get_model("facefinder", "CompanyMember")
    User = apps.get_model("auth", "User")

    for company in Company.objects.all().iterator():
        if not company.company_email:
            continue
        username = company.company_email[:150]
        user = User.objects.filter(email__iexact=company.company_email).first()
        if user is None:
            user = User.objects.create(
                username=username,
                email=company.company_email,
                password=company.password or make_password(None),
                first_name=company.first_name or "",
                last_name=company.last_name or "",
            )
        CompanyMember.objects.get_or_create(
            company_id=company.company_id,
            user_id=user.pk,
            defaults={
                "first_name": company.first_name or "",
                "last_name": company.last_name or "",
                "phone": company.phone or "",
                "role": "owner",
                "is_active": True,
            },
        )


class Migration(migrations.Migration):
    dependencies = [("facefinder", "0012_saas_models")]

    operations = [
        migrations.RunPython(move_legacy_owner_data, migrations.RunPython.noop),
        migrations.RemoveField(model_name="company", name="password"),
        migrations.RemoveField(model_name="company", name="first_name"),
        migrations.RemoveField(model_name="company", name="last_name"),
        migrations.RemoveField(model_name="company", name="phone"),
    ]
