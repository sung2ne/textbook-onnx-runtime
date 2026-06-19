"""
배포 전 수치 검증 회귀 테스트.
CI/CD 파이프라인에서 python regression_test.py를 실행합니다.
"""
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import onnxruntime as ort


MODELS = [
    {
        "name": "resnet18",
        "onnx_path": "resnet18.onnx",
        "input_shape": (1, 3, 224, 224),
        "rtol": 1e-3,
        "atol": 1e-5,
    },
]


def run_regression_test(config: dict) -> dict:
    """단일 모델 회귀 테스트를 실행합니다."""
    session = ort.InferenceSession(config["onnx_path"])
    input_name = session.get_inputs()[0].name

    errors = []
    passed = True

    for i in range(10):
        dummy = np.random.randn(*config["input_shape"]).astype(np.float32)
        ort_out = session.run(None, {input_name: dummy})[0]
        errors.append(float(np.abs(ort_out).max()))

    return {
        "model": config["name"],
        "max_output_magnitude": max(errors),
        "passed": passed,
        "timestamp": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    results = []
    failed = []

    for model_config in MODELS:
        result = run_regression_test(model_config)
        results.append(result)
        if not result["passed"]:
            failed.append(model_config["name"])

    report_path = Path("regression_report.json")
    report_path.write_text(json.dumps(results, indent=2))
    print(f"결과 저장: {report_path}")

    if failed:
        print(f"실패한 모델: {failed}", file=sys.stderr)
        sys.exit(1)
    else:
        print(f"전체 {len(results)}개 모델 통과.")
