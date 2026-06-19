import numpy as np
import torch
import onnxruntime as ort


def analyze_error_distribution(
    torch_model: torch.nn.Module,
    onnx_path: str,
    input_shape: tuple,
    n_samples: int = 100,
) -> None:
    """오차 분포를 분석합니다."""
    torch_model.eval()
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name

    abs_errors = []

    for _ in range(n_samples):
        dummy = torch.randn(*input_shape)
        with torch.no_grad():
            pt_out = torch_model(dummy).numpy().flatten()
        ort_out = session.run(None, {input_name: dummy.numpy()})[0].flatten()
        abs_errors.extend(np.abs(pt_out - ort_out).tolist())

    abs_errors = np.array(abs_errors)
    print(f"오차 분포 (n={len(abs_errors)}):")
    print(f"  평균: {abs_errors.mean():.2e}")
    print(f"  중앙값: {np.median(abs_errors):.2e}")
    print(f"  95 퍼센타일: {np.percentile(abs_errors, 95):.2e}")
    print(f"  99 퍼센타일: {np.percentile(abs_errors, 99):.2e}")
    print(f"  최대: {abs_errors.max():.2e}")
