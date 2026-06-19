from fastapi import BackgroundTasks


@app.post("/detect", response_model=DetectResponse)
async def detect(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> DetectResponse:
    # ... 추론 실행 ...
    result = DetectResponse(detections=detections, inference_ms=inference_ms)

    # 응답 반환 후 메트릭 기록 (추론에 영향 없음)
    background_tasks.add_task(_record_metrics, inference_ms, len(detections))

    return result


def _record_metrics(inference_ms: float, detection_count: int) -> None:
    """추론 결과를 외부 메트릭 시스템에 기록합니다."""
    # Prometheus, StatsD 등 연동 포인트
    pass
