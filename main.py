from contextlib import asynccontextmanager
from typing import AsyncGenerator
import time

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float = Field(..., description="왼쪽 상단 x 좌표 (픽셀)")
    y1: float = Field(..., description="왼쪽 상단 y 좌표 (픽셀)")
    x2: float = Field(..., description="오른쪽 하단 x 좌표 (픽셀)")
    y2: float = Field(..., description="오른쪽 하단 y 좌표 (픽셀)")


class Detection(BaseModel):
    bbox: BoundingBox
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_id: int = Field(..., ge=0)
    class_name: str


class DetectResponse(BaseModel):
    detections: list[Detection]
    inference_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    session = ort.InferenceSession(
        "models/yolov8n.onnx",
        providers=["CPUExecutionProvider"],
    )
    app.state.session = session
    app.state.input_name = session.get_inputs()[0].name
    app.state.output_name = session.get_outputs()[0].name
    yield


app = FastAPI(title="YOLOv8 Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict:
    session = request.app.state.session
    return {"status": "ok", "model": "yolov8n", "providers": session.get_providers()}


@app.post("/detect", response_model=DetectResponse)
async def detect(
    request: Request,
    file: UploadFile = File(...),
) -> DetectResponse:
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail=f"지원하지 않는 형식: {file.content_type}")

    image_bytes = await file.read()
    session = request.app.state.session
    input_name = request.app.state.input_name
    output_name = request.app.state.output_name

    input_tensor = _preprocess(image_bytes)

    start = time.perf_counter()
    raw_output = session.run([output_name], {input_name: input_tensor})[0]
    inference_ms = (time.perf_counter() - start) * 1000

    detections = _postprocess(raw_output)
    return DetectResponse(detections=detections, inference_ms=round(inference_ms, 2))


def _preprocess(image_bytes: bytes) -> np.ndarray:
    raise NotImplementedError("Ch 03에서 구현합니다.")


def _postprocess(raw_output: np.ndarray) -> list[Detection]:
    raise NotImplementedError("Ch 03에서 구현합니다.")
