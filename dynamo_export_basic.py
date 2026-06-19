import torch
import torchvision

model = torchvision.models.resnet18(weights=None)
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

onnx_program = torch.onnx.dynamo_export(
    model,
    dummy_input,
)
onnx_program.save("resnet18_dynamo.onnx")

print("변환 완료: resnet18_dynamo.onnx")
