
def compute_roi(
    model_label: str,
    accuracy: float,
    qps: float,
    hourly_cost_usd: float,
    daily_requests: int,
) -> None:
    """모델별 비용 효율을 출력합니다."""
    cost_per_1k = (hourly_cost_usd / (qps * 3600)) * 1000
    daily_cost = (daily_requests / 1000) * cost_per_1k

    print(f"[{model_label}]")
    print(f"  정확도: {accuracy:.2%}")
    print(f"  1K req 비용: ${cost_per_1k:.4f}")
    print(f"  일일 비용 ({daily_requests:,}건): ${daily_cost:.2f}")
    print()


compute_roi("FP32 on CPU (c7i.2xlarge)", 0.924, 80, 0.357, 500_000)
compute_roi("INT8 on GPU (g4dn.xlarge)", 0.911, 650, 0.526, 500_000)
compute_roi("INT8 on GPU (g5.xlarge)",  0.911, 1800, 1.006, 500_000)
