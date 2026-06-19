import torch
import onnx


class SimpleTransformerEncoder(torch.nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )
        self.encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = torch.nn.Linear(d_model, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        return self.fc(encoded[:, 0, :])


model = SimpleTransformerEncoder()
model.eval()

# 배치 2, 시퀀스 길이 16, d_model 128
dummy_input = torch.randn(2, 16, 128)

torch.onnx.export(
    model,
    dummy_input,
    "transformer_dynamic.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes={
        "input":  {0: "batch_size", 1: "seq_len"},
        "output": {0: "batch_size"},
    },
)

onnx_model = onnx.load("transformer_dynamic.onnx")
onnx.checker.check_model(onnx_model)
print("변환 완료: 배치와 시퀀스 길이 모두 동적.")
