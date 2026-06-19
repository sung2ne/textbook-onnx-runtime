import numpy as np
from onnxruntime import InferenceSession

session = InferenceSession("resnet18_dynamic_q.onnx")

x = np.random.randn(1, 3, 224, 224).astype(np.float32)
outputs = session.run(None, {"input": x})

logits = outputs[0]  # shape: (1, 1000)
top5 = logits[0].argsort()[-5:][::-1]
print("Top-5 클래스 인덱스:", top5)
