from datetime import timedelta
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import av
import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.utils import timezone

from facefinder.models import Company, Credential, IPVTransaction, VerificationRequest


def recording(closed_frame=None):
    # A dark frame marks the single-eye closure for the test landmark source.
    data = BytesIO()
    with av.open(data, "w", format="webm") as container:
        stream = container.add_stream("libvpx", rate=12)
        stream.width = stream.height = 64
        for i in range(12):
            pixels = np.full((64, 64, 3), 0 if i == closed_frame else 180, np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())
    return SimpleUploadedFile("video.webm", data.getvalue(), "video/webm")


def landmarks(frame):
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    for offset, indices in enumerate(((33, 160, 158, 133, 153, 144), (263, 387, 385, 362, 380, 373))):
        gap = 0 if offset == 0 and frame.mean() < 90 else 0.025
        for i, index in enumerate(indices):
            points[index].x = 0.3 + 0.2 * offset + (0.15 if i == 3 else 0)
            points[index].y = 0.45 + (0, -gap, -gap, 0, gap, gap)[i]
    return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=points)])


@override_settings(
    SECURE_SSL_REDIRECT=False,
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}},
)
class CaptureFlowTests(TestCase):
    def setUp(self):
        self.company = Company.objects.create(
            company_name="Test", slug="test", face_verification_credits=3, video_verification_credits=3,
        )
        credential = Credential.objects.create(
            company=self.company, client_id="test", client_secret_encrypted="test",
            capture_image=True, capture_video=True, auto_capture=True, eyes_open_strict=True,
            multiple_faces=False, hand_on_face=False, is_face_upside_down=False, face_center_check=False,
            age_check=True, gender_check=True,
        )
        self.item = IPVTransaction.objects.create(
            company=self.company, credential=credential, transaction_id="capture-test", created_at=timezone.now(),
        )
        VerificationRequest.objects.create(
            company=self.company, credential=credential, transaction=self.item,
            token_hash="capture-test", expires_at=timezone.now() + timedelta(minutes=5),
        )
        mesh = SimpleNamespace(process=landmarks)
        attributes = SimpleNamespace(analyze=lambda **kwargs: [{"age": 35, "gender": {"male": 80, "female": 20}}])
        for target, value in [
            ("capture_checks._face_mesh", mesh),
            ("capture_checks._load_dependencies", (cv2, None, None, None, np)),
            ("age._dependencies", (cv2, np, attributes)),
            ("gender._dependencies", (cv2, np, attributes)),
        ]:
            mock = patch("facefinder." + target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def submit(self, closed_frame=None):
        jpeg = cv2.imencode(".jpg", np.full((64, 64, 3), 180, np.uint8))[1].tobytes()
        return self.client.post(
            "/api/backend/verification/capture-test/capture/",
            {"image": SimpleUploadedFile("photo.jpg", jpeg, "image/jpeg"), "video": recording(closed_frame)},
            HTTP_ACCEPT="application/json",
        )

    def test_one_closed_eye_between_samples_rejects_before_charging_and_allows_retry(self):
        response = self.submit(closed_frame=1)
        self.assertEqual(response.status_code, 400)
        self.assertIn("eyes open", response.json()["detail"])
        self.assertFalse(self.item.media.exists())
        self.assertFalse(self.item.credit_entries.exists())
        self.assertEqual(self.submit().status_code, 200)
        self.assertEqual(self.item.credit_entries.count(), 2)
        self.assertEqual(self.item.media.count(), 2)

    @override_settings(FILE_UPLOAD_MAX_MEMORY_SIZE=0)
    def test_disk_uploads_share_decoded_pixels_and_save_serializable_reports(self):
        with patch.object(cv2, "imdecode", wraps=cv2.imdecode) as decode, \
                patch.object(cv2, "VideoCapture", wraps=cv2.VideoCapture) as open_video:
            response = self.submit()
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(decode.call_count, 1)
        # One pass counts frames, one reads them, independent of enabled reports.
        self.assertEqual(open_video.call_count, 2)
        self.item.refresh_from_db()
        reports = self.item.raw_data["capture"]["validation"]
        self.assertEqual(reports["video"]["capture_checks"]["eyes_open_frames_checked"], 12)
        self.assertEqual(reports["video"]["capture_checks"]["frames_checked"], 8)
        for check in ("gender_check", "age_check"):
            self.assertEqual(reports["image"][check]["frames_checked"], 1)
            self.assertEqual(reports["video"][check]["frames_checked"], 5)
        self.assertEqual(self.submit().status_code, 400)
        self.assertEqual(self.item.credit_entries.count(), 2)
