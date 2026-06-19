import torch

class ConditionalModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum() > 0:
            return x * 2
        return x * -1

model = ConditionalModel()
scripted = torch.jit.script(model)

dummy = torch.randn(1, 10)
torch.onnx.export(
    scripted,
    dummy,
    "conditional_model.onnx",
    opset_version=17,
)
