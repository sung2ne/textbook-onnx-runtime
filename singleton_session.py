import onnxruntime as ort

_session: ort.InferenceSession | None = None

def get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        _session = ort.InferenceSession(
            "resnet18.onnx",
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    return _session
