import time
import statistics
import concurrent.futures
import numpy as np
import onnxruntime as ort

def single_inference(session: ort.InferenceSession, dummy_input: dict) -> float:
    start = time.perf_counter()
    session.run(None, dummy_input)
    return (time.perf_counter() - start) * 1000   # ms


def load_test(model_path: str, n_requests: int = 500, n_workers: int = 4) -> dict:
    session = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    dummy = {input_meta.name: np.random.randn(*input_meta.shape).astype(np.float32)}

    latencies: list[float] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(single_inference, session, dummy) for _ in range(n_requests)]
        latencies = [f.result() for f in concurrent.futures.as_completed(futures)]

    latencies.sort()
    return {
        "p50": latencies[int(len(latencies) * 0.50)],
        "p99": latencies[int(len(latencies) * 0.99)],
        "p999": latencies[min(int(len(latencies) * 0.999), len(latencies) - 1)],
        "mean": statistics.mean(latencies),
    }


if __name__ == "__main__":
    result = load_test("model.onnx", n_requests=500, n_workers=4)
    print(f"p50: {result['p50']:.1f}ms")
    print(f"p99: {result['p99']:.1f}ms  ← SLO 기준")
    print(f"mean: {result['mean']:.1f}ms")
