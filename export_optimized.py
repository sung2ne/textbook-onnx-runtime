from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel
import numpy as np

opts = SessionOptions()
opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL

# 최적화된 모델 경로 지정 — 세션 로드 시점에 파일이 생성됨
opts.optimized_model_filepath = "model_optimized.onnx"

session = InferenceSession("model.onnx", sess_options=opts)

# 더미 입력으로 세션 워밍업 (최적화 파일 생성 트리거)
dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
session.run(None, {"input": dummy})

print("최적화된 모델이 model_optimized.onnx에 저장되었습니다.")
