"""Анализ одного неподвижного плана. Время задаётся периодом кадров."""
from pathlib import Path
import argparse
import csv
import json
import math
import os
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.special import expit


def grayscale(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.int16)


def extract(frame, background, compensate=True):
    """Вернуть состояние маски, признаки и маску крупнейшего объекта."""
    if frame.shape != background.shape or frame.ndim != 2 or min(frame.shape) < 12:
        raise ValueError("Размеры кадра и фона должны совпадать и быть не меньше 12 × 12")
    diff = frame.astype(np.int16) - background.astype(np.int16)
    border = np.concatenate((diff[0], diff[-1], diff[1:-1, 0], diff[1:-1, -1]))
    offset = np.median(border) if compensate else 0
    mask = np.abs(diff - offset) > 24
    labels, count = ndimage.label(mask)
    if count == 0:
        return "empty", None, mask
    areas = np.bincount(labels.ravel())[1:]
    idx = int(areas.argmax()) + 1
    area = int(areas[idx - 1])
    fraction = area / mask.size
    component = labels == idx
    if fraction < 0.035:
        return "empty", None, component
    if fraction > 0.68 or (areas >= 0.035 * mask.size).sum() > 1:
        return "unknown", None, component
    y, x = np.where(component)
    h, w = int(y.max()-y.min()+1), int(x.max()-x.min()+1)
    if x.min() == 0 or y.min() == 0 or x.max() == mask.shape[1]-1 or y.max() == mask.shape[0]-1:
        return "unknown", None, component
    features = [h/w, area/(h*w), float(np.mean(y >= y.min()+2*h/3)),
                float(np.mean((y-y.min()) / max(h-1, 1)))]
    return "object", features, component


def classify(frame, background, model, method="model", cutoff=0.70, compensate=True):
    status, features, _ = extract(frame, background, compensate)
    if status != "object":
        return status, None
    if method == "ratio":
        return ("standing" if features[0] >= 0.65 else "lying"), None
    z = (np.array(features) - model["mean"]) / model["scale"]
    prob = float(expit(np.dot(z, model["weights"]) + model["intercept"]))
    score = max(prob, 1 - prob)
    label = "standing" if prob >= 0.5 else "lying"
    return (label if score >= cutoff else "unknown"), score


class Episode:
    def __init__(self, limit):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Порог должен быть положительным")
        self.limit = limit
        self.duration = 0.0
        self.sent = False

    def step(self, label, seconds):
        if label != "lying":
            self.duration, self.sent = 0.0, False
            return False
        self.duration += seconds
        if not self.sent and self.duration + 1e-9 >= self.limit:
            self.sent = True
            return True
        return False


def analyze(folder, background_path, model_path, output, step=1.0, limit=8.0):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Период должен быть положительным")
    background = grayscale(background_path)
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    machine = Episode(limit)
    # Имена 000000.png, 000001.png, ... позволяют заметить потерянный кадр.
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise ValueError("В каталоге кадров отсутствуют PNG")
    indices = [int(p.stem) for p in paths]
    if indices != sorted(set(indices)) or any(i < 0 for i in indices):
        raise ValueError("Нужны уникальные числовые имена с ведущими нулями")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    by_index = dict(zip(indices, paths))
    if indices[-1] > 1_000_000:
        raise ValueError("Номер кадра превышает предел одного запуска")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=output.parent, delete=False) as handle:
            tmp = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(["frame","start_s","end_s","state","score","lying_s","review"])
            for index in range(indices[-1] + 1):
                if index in by_index:
                    state, score = classify(grayscale(by_index[index]), background, model)
                else:
                    state, score = "unknown", None
                event = machine.step(state, step)
                writer.writerow([index, f"{index*step:.3f}", f"{(index+1)*step:.3f}", state,
                                 "" if score is None else f"{score:.4f}",
                                 f"{machine.duration:.3f}", int(event)])
        os.replace(tmp, output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["frames", "background", "model", "output"]:
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--limit", type=float, default=8.0)
    options = parser.parse_args()
    analyze(options.frames, options.background, options.model, options.output,
            options.step, options.limit)
