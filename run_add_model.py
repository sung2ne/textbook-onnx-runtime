import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("add.onnx", providers=["CPUExecutionProvider"])

x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
y = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)

result = sess.run(["Z"], {"X": x, "Y": y})
print(f"X + Y = {result[0]}")
# X + Y = [[11. 22. 33.]]
