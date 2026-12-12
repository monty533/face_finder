from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0026_remove_ration_card_document_type"),
    ]

    operations = [
        migrations.AddField(
            model_name="credential",
            name="capture_image",
            field=models.BooleanField(default=True),
        ),
    ]
