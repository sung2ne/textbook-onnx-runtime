import torch
import onnx


def export_to_onnx(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: str,
    input_names: list[str],
    output_names: list[str],
    opset_version: int = 17,
) -> None:
    """PyTorch 모델을 ONNX 파일로 내보냅니다."""
    model.eval()

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        do_constant_folding=True,
    )

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"변환 완료: {output_path}")
    print(f"  opset: {onnx_model.opset_import[0].version}")
    print(f"  입력: {[i.name for i in onnx_model.graph.input]}")
    print(f"  출력: {[o.name for o in onnx_model.graph.output]}")


if __name__ == "__main__":
    import torchvision

    model = torchvision.models.resnet18(weights=None)
    dummy = torch.randn(1, 3, 224, 224)

    export_to_onnx(
        model=model,
        dummy_input=dummy,
        output_path="resnet18.onnx",
        input_names=["input"],
        output_names=["output"],
    )
