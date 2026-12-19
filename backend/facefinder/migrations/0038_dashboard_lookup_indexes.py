from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("facefinder", "0037_creditledger_idempotency_key")]
    operations = [
        migrations.AddIndex(
            model_name="ipvtransaction",
            index=models.Index(fields=["transaction_id"], name="ff_transaction_lookup"),
        ),
        migrations.AddIndex(
            model_name="ipvtransaction",
            index=models.Index(
                fields=["company", "status", "-created_at", "-transaction_pk"], name="ff_transaction_status_page",
            ),
        ),
        migrations.AddIndex(
            model_name="auditlog",
            index=models.Index(fields=["company", "-created_at", "-audit_id"], name="ff_audit_page"),
        ),
        migrations.AddIndex(
            model_name="creditledger",
            index=models.Index(fields=["company", "-created_at", "-ledger_id"], name="ff_credit_page"),
        ),
    ]
