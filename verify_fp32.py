import numpy as np
import torch
import onnxruntime as ort


def verify_onnx_fp32(
    torch_model: torch.nn.Module,
    onnx_path: str,
    input_shape: tuple,
    n_samples: int = 10,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> dict:
    """FP32 ONNX 모델을 PyTorch와 비교 검증합니다."""
    torch_model.eval()
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name

    max_abs_errors = []
    max_rel_errors = []

    for _ in range(n_samples):
        dummy = torch.randn(*input_shape)

        with torch.no_grad():
            pt_out = torch_model(dummy).numpy()

        ort_out = session.run(None, {input_name: dummy.numpy()})[0]

        abs_err = np.abs(pt_out - ort_out).max()
        rel_err = (np.abs(pt_out - ort_out) / (np.abs(pt_out) + 1e-8)).max()

        max_abs_errors.append(float(abs_err))
        max_rel_errors.append(float(rel_err))

        np.testing.assert_allclose(pt_out, ort_out, rtol=rtol, atol=atol)

    result = {
        "samples": n_samples,
        "max_abs_error": max(max_abs_errors),
        "mean_abs_error": float(np.mean(max_abs_errors)),
        "max_rel_error": max(max_rel_errors),
        "rtol": rtol,
        "atol": atol,
        "passed": True,
    }
    return result


if __name__ == "__main__":
    import torchvision

    model = torchvision.models.resnet18(weights=None)
    result = verify_onnx_fp32(
        torch_model=model,
        onnx_path="resnet18.onnx",
        input_shape=(1, 3, 224, 224),
    )
    print("검증 결과:")
    for k, v in result.items():
        print(f"  {k}: {v}")
