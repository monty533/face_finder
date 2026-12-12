import json
from datetime import timedelta

from django.test import Client, TestCase, override_settings
from django.utils import timezone

from facefinder.models import Company, Credential, IPVTransaction, VerificationRequest


@override_settings(SECURE_SSL_REDIRECT=False)
class PublicEndpointSmokeTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_health_endpoint_is_available(self):
        response = self.client.get("/api/health/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "service": "facefinder-api"})

    def test_webhook_rejects_unknown_transaction(self):
        response = self.client.post(
            "/api/backend/webhooks/verification/",
            data=json.dumps({"transaction_id": "missing-transaction"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Transaction not found."})

    def test_webhook_rejects_invalid_base64(self):
        company = Company.objects.create(company_name="Smoke Company", slug="smoke-company")
        credential = Credential.objects.create(
            company=company,
            client_id="smoke-client",
            client_secret_encrypted="test-secret",
        )
        IPVTransaction.objects.create(
            company=company,
            credential=credential,
            transaction_id="smoke-transaction",
            created_at=timezone.now(),
        )
        response = self.client.post(
            "/api/backend/webhooks/verification/",
            data=json.dumps({
                "transaction_id": "smoke-transaction",
                "image_base64": "not-base64",
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "Invalid image_base64."})

    def _create_verification(self, *, expires_at=None, status=IPVTransaction.INITIATED, used_at=None):
        company = Company.objects.create(
            company_name="Lifecycle Company",
            slug=f"lifecycle-{Company.objects.count()}",
        )
        credential = Credential.objects.create(
            company=company,
            client_id=f"lifecycle-client-{company.company_id}",
            client_secret_encrypted="test-secret",
        )
        transaction = IPVTransaction.objects.create(
            company=company,
            credential=credential,
            transaction_id=f"lifecycle-transaction-{company.company_id}",
            status=status,
            created_at=timezone.now(),
        )
        verification = VerificationRequest.objects.create(
            company=company,
            credential=credential,
            transaction=transaction,
            token_hash=f"lifecycle-token-{company.company_id}",
            expires_at=expires_at or timezone.now() + timedelta(days=1),
            used_at=used_at,
        )
        return transaction, verification

    def test_transaction_information_reports_expired_link(self):
        transaction, _ = self._create_verification(
            expires_at=timezone.now() - timedelta(seconds=1),
        )

        response = self.client.get(
            f"/api/backend/get_transaction_information/{transaction.transaction_id}/",
        )

        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.json(), {"detail": "Verification link has expired."})

    def test_transaction_information_reports_already_used_link(self):
        transaction, _ = self._create_verification(
            status=IPVTransaction.CAPTURED,
            used_at=timezone.now(),
        )

        response = self.client.get(
            f"/api/backend/get_transaction_information/{transaction.transaction_id}/",
        )

        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.json(), {"detail": "Verification link has already been used."})
