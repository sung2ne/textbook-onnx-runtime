import torch
import torchvision
import onnxruntime as ort
import numpy as np

model = torchvision.models.resnet18(weights=None)
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

onnx_program = torch.onnx.dynamo_export(model, dummy_input)
onnx_program.save("resnet18_dynamo.onnx")

# PyTorch 추론
with torch.no_grad():
    pt_output = model(dummy_input).numpy()

# ORT 추론
session = ort.InferenceSession("resnet18_dynamo.onnx")
input_name = session.get_inputs()[0].name
ort_output = session.run(None, {input_name: dummy_input.numpy()})[0]

# 비교
np.testing.assert_allclose(pt_output, ort_output, rtol=1e-3, atol=1e-5)
print("수치 검증 통과.")
