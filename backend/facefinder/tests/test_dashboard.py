from django.contrib.auth import get_user_model
from django.db import connection
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from rest_framework.test import APIClient

from facefinder.models import AuditLog, Company, CompanyMember, Credential, CreditLedger, IPVTransaction


@override_settings(SECURE_SSL_REDIRECT=False)
class DashboardTests(TestCase):
    def setUp(self):
        user = get_user_model().objects.create_user("viewer", email="viewer@example.org")
        self.client = APIClient()
        self.client.force_authenticate(user)
        self.company = Company.objects.create(company_name="Example", slug="example")
        self.member = CompanyMember.objects.create(company=self.company, user=user, first_name="Test", last_name="User")
        Credential.objects.create(company=self.company, client_id="example", client_secret_encrypted="hidden")

    def test_summary_counts_and_filtered_pages_are_company_scoped(self):
        other = Company.objects.create(company_name="Other", slug="other")
        for i, status in enumerate(["captured", "initiated", "captured", "failed", "captured"]):
            IPVTransaction.objects.create(
                company=self.company if i < 4 else other, transaction_id=str(i), status=status,
                raw_data={"capture": {"validation": {}}}, created_at=timezone.now(),
            )
        summary = self.client.get("/api/dashboard/summary/").json()
        self.assertEqual((summary["transactions"], summary["captured"], summary["initiated"]), (4, 2, 1))
        self.assertEqual(summary["credentials"], 1)
        with CaptureQueriesContext(connection) as queries:
            page = self.client.get("/api/transactions/?status=captured&page=2&page_size=1").json()
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["transactions"][0]["transaction_id"], "0")
        self.assertFalse(any("raw_data" in query["sql"] for query in queries))
        self.assertNotIn("client_secret", self.client.get("/api/credentials/").json()["credentials"][0])

    def test_audit_and_credit_actors_do_not_require_extra_queries_per_row(self):
        for i in range(6):
            member = self.member if i % 2 else None
            AuditLog.objects.create(company=self.company, member=member, action="test")
            CreditLedger.objects.create(
                company=self.company, member=member, credit_type="face", action="recharge", amount=1, balance_after=i + 1,
            )
        with self.assertNumQueries(3):
            audit = self.client.get("/api/audit_logs/").json()["audit_logs"]
        with self.assertNumQueries(2):
            ledger = self.client.get("/api/credits/").json()["ledger"]
        with self.assertNumQueries(2):
            members = self.client.get("/api/members/").json()["members"]
        self.assertEqual(members[0]["email"], "viewer@example.org")
        self.assertEqual({row["actor"] for row in audit}, {"viewer@example.org", "system"})
        self.assertEqual({row["actor"] for row in ledger}, {"Test User", "System"})
