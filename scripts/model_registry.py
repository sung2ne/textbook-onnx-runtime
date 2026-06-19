import shutil
from pathlib import Path

REGISTRY_DIR = Path("model_registry")
CURRENT_SYMLINK = Path("models/classifier_int8.onnx")


def promote_model(version: str) -> None:
    """새 모델을 current로 승격합니다."""
    versioned = REGISTRY_DIR / version / "classifier_int8.onnx"
    if not versioned.exists():
        raise FileNotFoundError(f"모델 없음: {versioned}")
    CURRENT_SYMLINK.unlink(missing_ok=True)
    CURRENT_SYMLINK.symlink_to(versioned.resolve())
    print(f"승격 완료: {version}")


def rollback_model(target_version: str) -> None:
    """지정한 버전으로 롤백합니다."""
    print(f"롤백 시작: {target_version}")
    promote_model(target_version)
    print("롤백 완료. 서비스를 재시작하세요.")
