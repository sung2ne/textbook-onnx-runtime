import torch
import torchvision
import onnx

model = torchvision.models.resnet18(weights=None)
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "resnet18_dynamic_batch.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes={
        "input":  {0: "batch_size"},
        "output": {0: "batch_size"},
    },
)

onnx_model = onnx.load("resnet18_dynamic_batch.onnx")
onnx.checker.check_model(onnx_model)
print("변환 완료: 배치 크기 동적.")

# 입력 shape 확인
for inp in onnx_model.graph.input:
    dims = [d.dim_param if d.dim_param else d.dim_value
            for d in inp.type.tensor_type.shape.dim]
    print(f"입력 '{inp.name}' shape: {dims}")
