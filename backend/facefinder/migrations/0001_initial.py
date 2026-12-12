from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    initial = True
    dependencies = []
    operations = [
        migrations.CreateModel(name="Company", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
            ("name", models.CharField(max_length=120)), ("slug", models.SlugField(unique=True)),
            ("plan", models.CharField(default="Growth", max_length=60)), ("credits", models.PositiveIntegerField(default=0)),
            ("created_at", models.DateTimeField(auto_now_add=True)),
        ]),
        migrations.CreateModel(name="IPVTransaction", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
            ("transaction_id", models.CharField(max_length=64, unique=True)), ("latitude", models.DecimalField(blank=True, decimal_places=7, max_digits=10, null=True)),
            ("longitude", models.DecimalField(blank=True, decimal_places=7, max_digits=10, null=True)), ("status", models.CharField(choices=[("captured", "Captured"), ("initiated", "Initiated"), ("failed", "Failed")], max_length=20)),
            ("has_image", models.BooleanField(default=True)), ("has_video", models.BooleanField(default=True)), ("location", models.CharField(max_length=120)), ("created_at", models.DateTimeField()),
            ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="transactions", to="facefinder.company")),
        ], options={"ordering": ["-created_at"]}),
        migrations.CreateModel(name="Credential", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")), ("client_id", models.CharField(max_length=40)), ("client_secret_hint", models.CharField(max_length=80)), ("capture_video", models.BooleanField(default=False)), ("is_active", models.BooleanField(default=True)), ("created_at", models.DateTimeField(auto_now_add=True)),
            ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="credentials", to="facefinder.company")),
        ]),
        migrations.CreateModel(name="AuditLog", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")), ("event", models.CharField(max_length=160)), ("actor", models.CharField(max_length=120)), ("status", models.CharField(max_length=20)), ("created_at", models.DateTimeField()),
            ("company", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="audit_logs", to="facefinder.company")),
        ], options={"ordering": ["-created_at"]}),
    ]
