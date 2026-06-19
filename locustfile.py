import os
import random

from locust import HttpUser, task, between


# 테스트 이미지 경로 (로컬에 미리 준비)
IMAGE_DIR = os.environ.get("IMAGE_DIR", "test_images")
IMAGE_FILES = [
    os.path.join(IMAGE_DIR, f)
    for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]


class DetectionUser(HttpUser):
    """단일 사용자의 행동을 시뮬레이션합니다."""
    wait_time = between(0.1, 0.5)  # 요청 사이 대기 시간 (초)

    @task(10)
    def detect_image(self) -> None:
        """POST /detect 호출 — 가장 자주 실행되는 시나리오."""
        image_path = random.choice(IMAGE_FILES)
        with open(image_path, "rb") as f:
            self.client.post(
                "/detect",
                files={"file": (os.path.basename(image_path), f, "image/jpeg")},
                name="/detect",  # 통계 그룹핑 이름
            )

    @task(1)
    def health_check(self) -> None:
        """GET /health 호출 — 주기적으로 상태 확인."""
        self.client.get("/health", name="/health")
