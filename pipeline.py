"""YOLOv8 ONNX 추론을 위한 전·후처리 파이프라인."""
import io

import numpy as np
from fastapi import HTTPException
from PIL import Image

from main import BoundingBox, Detection

IMGSZ = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
