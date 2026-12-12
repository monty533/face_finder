from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [
        ("facefinder", "0027_credential_capture_image"),
    ]

    operations = [
        migrations.AddField(
            model_name="company",
            name="face_verification_credits",
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.AddField(
            model_name="company",
            name="video_verification_credits",
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.CreateModel(
            name="CreditLedger",
            fields=[
                ("ledger_id", models.BigAutoField(primary_key=True, serialize=False)),
                ("credit_type", models.CharField(choices=[("face", "Face verification"), ("video", "Video verification")], max_length=16)),
                ("action", models.CharField(choices=[("recharge", "Recharge"), ("consume", "Consume")], max_length=16)),
                ("amount", models.PositiveIntegerField()),
                ("balance_after", models.PositiveIntegerField()),
                ("metadata", models.JSONField(blank=True, default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="credit_ledger", to="facefinder.company")),
                ("member", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="credit_entries", to="facefinder.companymember")),
                ("transaction", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="credit_entries", to="facefinder.ipvtransaction")),
            ],
            options={"ordering": ["-created_at"]},
        ),
    ]
