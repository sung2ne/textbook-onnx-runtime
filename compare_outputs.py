import numpy as np
import torch
import onnxruntime as ort
from ultralytics import YOLO

# PyTorch 추론
pt_model = YOLO("yolov8n.pt")
pt_model.model.eval()

dummy_tensor = torch.randn(1, 3, 640, 640)
with torch.no_grad():
    pt_out = pt_model.model(dummy_tensor)[0].numpy()

# ORT 추론 (같은 입력)
session = ort.InferenceSession(
    "yolov8n.onnx",
    providers=["CPUExecutionProvider"],
)
input_name = session.get_inputs()[0].name
ort_out = session.run(None, {input_name: dummy_tensor.numpy()})[0]

# 수치 비교
max_diff = np.abs(pt_out - ort_out).max()
mean_diff = np.abs(pt_out - ort_out).mean()
print(f"최대 차이: {max_diff:.6f}")
print(f"평균 차이: {mean_diff:.6f}")

# 허용 범위: float32 수치 오차 내
np.testing.assert_allclose(pt_out, ort_out, atol=1e-4, rtol=1e-4)
print("수치 비교 통과.")
