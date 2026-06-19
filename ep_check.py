import onnxruntime as ort

def check_available_eps() -> list[str]:
    """사용 가능한 EP 목록을 반환합니다."""
    available = ort.get_available_providers()
    print(f"[EP Check] 사용 가능한 EP: {available}")
    return available


def build_session_with_fallback(model_path: str) -> ort.InferenceSession:
    """EP 가용성에 따라 최적 세션을 생성합니다."""
    available = check_available_eps()

    preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    providers = [ep for ep in preferred if ep in available]

    session = ort.InferenceSession(model_path, providers=providers)

    active = session.get_providers()
    print(f"[EP Check] 실제 사용 EP: {active[0]}")
    return session


if __name__ == "__main__":
    session = build_session_with_fallback("model.onnx")
    print("세션 준비 완료.")
