import numpy as np
import onnxruntime as ort
import json

opts = ort.SessionOptions()
opts.enable_profiling = True   # 프로파일링 활성화

sess = ort.InferenceSession("resnet18.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)

# warmup
for _ in range(3):
    sess.run(None, {"input": dummy})

# 프로파일링 데이터 수집
for _ in range(5):
    sess.run(None, {"input": dummy})

# 결과 파일 경로 반환
profile_file = sess.end_profiling()
print(f"프로파일 파일: {profile_file}")

# 상위 5개 노드 출력
with open(profile_file) as f:
    data = json.load(f)

node_times = [
    (e["args"].get("op_name", ""), e["dur"])
    for e in data
    if e.get("cat") == "Node" and "dur" in e
]
node_times.sort(key=lambda x: -x[1])
print("\n가장 느린 노드 Top 5:")
for op, dur in node_times[:5]:
    print(f"  {op}: {dur / 1000:.2f} ms")
