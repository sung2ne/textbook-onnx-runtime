import torch
import onnx
from onnxruntime.training import artifacts

class SimpleMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(128, 64)
        self.fc2 = torch.nn.Linear(64, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


model = SimpleMLP()
dummy_input = torch.randn(1, 128)

torch.onnx.export(
    model,
    dummy_input,
    "mlp_base.onnx",
    opset_version=18,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)

# 학습 아티팩트 생성
onnx_model = onnx.load("mlp_base.onnx")
requires_grad = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]

artifacts.generate_artifacts(
    onnx_model,
    requires_grad=requires_grad,
    loss=artifacts.LossType.CrossEntropyLoss,
    optimizer=artifacts.OptimType.AdamW,
    artifact_directory="training_artifacts",
)
print("학습 아티팩트 생성 완료.")
