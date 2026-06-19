import numpy as np
from onnxruntime.training.api import CheckpointState

def extract_weight_diff(
    before_path: str,
    after_path: str,
) -> dict[str, np.ndarray]:
    """학습 전후 체크포인트 차이를 반환합니다."""
    before = CheckpointState.load_checkpoint(before_path)
    after = CheckpointState.load_checkpoint(after_path)
    diff = {}
    for name in before.keys():
        diff[name] = after[name] - before[name]
    return diff


def aggregate_diffs(diffs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """여러 기기의 weight diff를 단순 평균합니다 (FedAvg)."""
    keys = diffs[0].keys()
    return {k: np.mean([d[k] for d in diffs], axis=0) for k in keys}
