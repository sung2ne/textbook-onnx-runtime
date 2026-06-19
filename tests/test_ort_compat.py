import numpy as np
import onnxruntime as ort
import pytest

MODEL_PATHS = [
    "models/classifier_opset17.onnx",
    "models/classifier_opset19.onnx",
]


@pytest.mark.parametrize("model_path", MODEL_PATHS)
def test_model_runs(model_path):
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inputs = {inp.name: np.zeros(inp.shape, dtype=np.float32) for inp in session.get_inputs()}
    outputs = session.run(None, inputs)
    assert outputs is not None
    assert len(outputs) > 0
