import numpy as np
from onnxruntime.training.api import CheckpointState, Module, Optimizer

# 아티팩트 로드
state = CheckpointState.load_checkpoint("training_artifacts/checkpoint")
module = Module(
    "training_artifacts/training_model.onnx",
    state,
    "training_artifacts/eval_model.onnx",
)
optimizer = Optimizer("training_artifacts/optimizer_model.onnx", module)


def train_one_epoch(data: list[tuple[np.ndarray, np.ndarray]]) -> float:
    module.train()
    total_loss = 0.0
    for x_batch, y_batch in data:
        loss = module(x_batch, y_batch)
        optimizer.step()
        module.lazy_reset_grad()
        total_loss += float(loss)
    return total_loss / len(data)


# 더미 데이터로 1 에포크 학습
dummy_data = [
    (np.random.randn(16, 128).astype(np.float32), np.random.randint(0, 10, 16).astype(np.int64))
    for _ in range(10)
]

loss = train_one_epoch(dummy_data)
print(f"에포크 평균 손실: {loss:.4f}")

# 체크포인트 저장
CheckpointState.save_checkpoint(state, "training_artifacts/checkpoint_updated")
print("체크포인트 저장 완료.")
