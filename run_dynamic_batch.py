import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("resnet18_dynamic_batch.onnx")
input_name = session.get_inputs()[0].name

for batch_size in [1, 4, 8, 16]:
    dummy = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
    output = session.run(None, {input_name: dummy})[0]
    print(f"배치 {batch_size}: 출력 shape {output.shape}")
