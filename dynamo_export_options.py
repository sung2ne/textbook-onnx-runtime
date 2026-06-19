import torch
import torchvision
from torch.onnx import ExportOptions

model = torchvision.models.resnet18(weights=None)
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

export_options = ExportOptions(
    opset_version=18,
    dynamic_shapes=False,
)

onnx_program = torch.onnx.dynamo_export(
    model,
    dummy_input,
    export_options=export_options,
)
onnx_program.save("resnet18_dynamo_op18.onnx")

print("변환 완료 (opset 18).")
