import logging
import onnxruntime as ort

logger = logging.getLogger(__name__)

def create_session(model_path: str) -> ort.InferenceSession:
    session = ort.InferenceSession(
        model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active_ep = session.get_providers()[0]

    if active_ep == "CPUExecutionProvider":
        logger.warning(
            "CUDA EP 초기화 실패. CPU fallback으로 실행됩니다. "
            "성능이 낮을 수 있습니다."
        )
    else:
        logger.info(f"EP: {active_ep} 으로 세션 초기화 완료.")

    return session
