import os
from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel

opts = SessionOptions()
opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL

# CPU 코어 수에 맞춰 자동 설정
cpu_count = os.cpu_count() or 4
opts.intra_op_num_threads = min(cpu_count, 8)  # 8개 이상은 대개 이점 없음
opts.inter_op_num_threads = 1

session = InferenceSession("model.onnx", sess_options=opts)
