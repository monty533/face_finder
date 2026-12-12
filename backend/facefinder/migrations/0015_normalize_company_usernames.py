import uuid

from django.db import migrations


def normalize_company_usernames(apps, schema_editor):
    CompanyMember = apps.get_model("facefinder", "CompanyMember")
    User = apps.get_model("auth", "User")

    for membership in CompanyMember.objects.select_related("company", "user").filter(role="owner").iterator():
        company = membership.company
        user = membership.user
        prefix = f"{company.slug[:113]}_"
        if user.username.startswith(prefix):
            continue

        while True:
            username = f"{prefix}{uuid.uuid4()}"
            if not User.objects.filter(username=username).exists():
                break
        user.username = username
        user.save(update_fields=["username"])


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0014_company_field_limits"),
    ]

    operations = [
        migrations.RunPython(normalize_company_usernames, migrations.RunPython.noop),
    ]
