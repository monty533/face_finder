from django.db import migrations, models


def enable_existing_face_center_checks(apps, schema_editor):
    Credential = apps.get_model("facefinder", "Credential")
    Credential.objects.filter(face_center_check=False).update(face_center_check=True)


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0019_remove_ipvtransaction_map_url"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="eyes_open_strict",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="credential",
            name="multiple_faces",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="credential",
            name="hand_on_face",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="credential",
            name="face_brightness",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="credential",
            name="is_face_upside_down",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="credential",
            name="motion_blur",
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name="credential",
            name="face_mask",
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name="credential",
            name="nakedness_detection",
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name="credential",
            name="mail_alert",
            field=models.BooleanField(default=False),
        ),
        migrations.AlterField(
            model_name="credential",
            name="face_center_check",
            field=models.BooleanField(default=True),
        ),
        migrations.RunPython(enable_existing_face_center_checks, migrations.RunPython.noop),
    ]
