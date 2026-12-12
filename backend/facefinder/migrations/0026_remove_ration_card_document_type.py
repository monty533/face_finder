from django.db import migrations


def clear_removed_document_type(apps, schema_editor):
    Credential = apps.get_model("facefinder", "Credential")
    Credential.objects.filter(document_type="ration_card").update(document_type="")


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0025_credential_document_type"),
    ]

    operations = [
        migrations.RunPython(clear_removed_document_type, migrations.RunPython.noop),
    ]
