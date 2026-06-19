import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "yolov8n.onnx",
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

dummy = np.random.rand(1, 3, 640, 640).astype(np.float32)
outputs = session.run([output_name], {input_name: dummy})

print(f"출력 shape: {outputs[0].shape}")
# 예상: (1, 84, 8400) — 84 = 4(bbox) + 80(클래스)
