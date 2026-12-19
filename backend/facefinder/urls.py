# pyrefly: ignore[missing-import]
from django.urls import path
from . import views

urlpatterns = [
    path("health/", views.health),
    path("auth/login/", views.login_view),
    path("auth/refresh/", views.refresh_token_view),
    path("auth/logout/", views.logout_view),
    path("auth/me/", views.me),
    path("companies/", views.create_company),
    path("backend/generate_token_for_ipv_credentials/", views.generate_ipv_token_view),
    path("backend/initiate_request/", views.initiate_request_view),
    path("backend/verification_session/", views.verification_session_view),
    path("backend/get_transaction_information/<str:transaction_id>/", views.transaction_information_view),
    path("backend/verification/<str:transaction_id>/qr/", views.generate_verification_qr_view),
    path("backend/verification/<str:transaction_id>/qr-events/", views.verification_qr_events_view),
    path("backend/verification/<str:transaction_id>/capture/", views.capture_verification_view),
    path("backend/webhooks/verification/", views.verification_webhook_view),
    path("backend/generate_token_for_export_data/", views.generate_export_token_view),
    path("backend/export_data/", views.export_data_view),
    path("dashboard/summary/", views.summary),
    path("credits/", views.credits),
    path("companies/credits/recharge/", views.recharge_credits),
    path("members/", views.members),
    path("credentials/", views.credentials),
    path("credentials/<int:credential_id>/rotate/", views.rotate_credential_secret),
    path("credentials/<int:credential_id>/", views.credential_detail),
    path("transactions/", views.transactions),
    path("audit_logs/", views.audit_logs),
]
