import onnxruntime as ort

opts = ort.SessionOptions()

# 그래프 최적화 레벨
# ORT_DISABLE_ALL = 0
# ORT_ENABLE_BASIC = 1 (상수 폴딩, identity 제거 등)
# ORT_ENABLE_EXTENDED = 2 (더 공격적인 융합)
# ORT_ENABLE_ALL = 99 (최대 최적화)
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# CPU 추론 스레드 수 (0 = 코어 수 자동 설정)
opts.intra_op_num_threads = 4   # 단일 연산 내 병렬 스레드
opts.inter_op_num_threads = 1   # 연산 간 병렬 스레드

# 최적화된 그래프를 파일로 저장 (재사용 가능)
opts.optimized_model_filepath = "resnet18_optimized.onnx"

sess = ort.InferenceSession(
    "resnet18.onnx",
    sess_options=opts,
    providers=["CPUExecutionProvider"],
)
print("세션 생성 완료.")
