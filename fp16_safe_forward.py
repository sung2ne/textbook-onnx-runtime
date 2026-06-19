import torch


class FP16SafeModel(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(-100, 100)   # FP16 안전 범위로 제한
        return self.base(x)
