from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
import shutil

import cv2
import numpy as np


MODEL_NAME = "buildvision-hazards-v0.3.onnx"
MODEL_URL = (
    "https://huggingface.co/constructelligence/"
    "construction-site-safety-hazards/resolve/main/" + MODEL_NAME
)
SIZE = 640

LABELS = {
    0: "PESSOA",
    1: "CAPACETE",
    2: "SEM CAPACETE",
}

COLORS = {
    0: (235, 186, 65),
    1: (65, 220, 100),
    2: (65, 65, 240),
}


@dataclass
class Detection:
    cls: int
    score: float
    box: tuple[int, int, int, int]


def ensure_model(path: Path):
    if path.is_file():
        return path

    if path.name != MODEL_NAME:
        raise FileNotFoundError(f"Modelo nao encontrado: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")

    try:
        with urlopen(MODEL_URL, timeout=60) as response, tmp.open("wb") as dest:
            shutil.copyfileobj(response, dest)

        if tmp.stat().st_size < 1_000_000:
            raise RuntimeError("Download incompleto ou resposta invalida.")

        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

    return path


def preprocess(frame):
    h, w = frame.shape[:2]
    scale = min(SIZE / w, SIZE / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2

    padded = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    padded[top : top + nh, left : left + nw] = cv2.resize(frame, (nw, nh))

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0

    return tensor, scale, left, top


def decode(output, shape, scale, left, top, conf, iou=0.45):
    data = np.asarray(output)

    if data.ndim != 3 or data.shape[0] != 1:
        raise ValueError(f"Saida ONNX inesperada: {data.shape}")

    rows = data[0]
    if rows.shape[0] > rows.shape[1]:
        rows = rows.T

    if not 7 <= rows.shape[0] <= 100:
        raise ValueError(f"Formato de saida incompativel: {data.shape}")

    scores = rows[4:]
    classes = scores.argmax(axis=0)
    confidence = scores.max(axis=0)
    valid = (
        np.isfinite(rows).all(axis=0)
        & (confidence >= conf)
        & np.isin(classes, list(LABELS))
    )

    h, w = shape[:2]
    groups = {cls: [] for cls in LABELS}

    for idx in np.flatnonzero(valid):
        cx, cy, bw, bh = rows[:4, idx]

        x1 = int(np.clip(round((cx - bw / 2 - left) / scale), 0, w - 1))
        y1 = int(np.clip(round((cy - bh / 2 - top) / scale), 0, h - 1))
        x2 = int(np.clip(round((cx + bw / 2 - left) / scale), 0, w - 1))
        y2 = int(np.clip(round((cy + bh / 2 - top) / scale), 0, h - 1))

        if x2 > x1 and y2 > y1:
            cls = int(classes[idx])
            groups[cls].append(
                Detection(
                    cls,
                    float(confidence[idx]),
                    (x1, y1, x2, y2),
                )
            )

    result = []

    for detections in groups.values():
        if not detections:
            continue

        boxes = [
            [x1, y1, x2 - x1, y2 - y1]
            for x1, y1, x2, y2 in (d.box for d in detections)
        ]
        keep = cv2.dnn.NMSBoxes(
            boxes,
            [d.score for d in detections],
            conf - 1e-7,
            iou,
        )
        result.extend(
            detections[int(index)]
            for index in np.asarray(keep).reshape(-1)
        )

    return result


class Detector:
    def __init__(self, model: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(ensure_model(model)), providers=["CPUExecutionProvider"],)
        self.input = self.session.get_inputs()[0].name

    def detect(self, frame, conf):
        tensor, scale, left, top = preprocess(frame)
        raw = self.session.run(None, {self.input: tensor})[0]
        return decode(raw, frame.shape, scale, left, top, conf)