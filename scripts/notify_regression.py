import os
import json
import urllib.request

SLACK_WEBHOOK_URL = os.environ["SLACK_WEBHOOK_URL"]


def notify_slack(fp32_acc: float, int8_acc: float, drop: float) -> None:
    message = {
        "text": (
            f":warning: *양자화 정확도 회귀 감지*\n"
            f"FP32: `{fp32_acc:.4f}` → INT8: `{int8_acc:.4f}` "
            f"(하락: `{drop:.4f}`)\n"
            "모델 레지스트리 롤백을 검토하세요."
        )
    }
    data = json.dumps(message).encode("utf-8")
    req = urllib.request.Request(
        SLACK_WEBHOOK_URL,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req)
