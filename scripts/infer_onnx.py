"""Standalone CPU inference demo using the TACO-Clean ONNX MobileNetV3-Large model.

Usage:
    python scripts/infer_onnx.py path/to/image.jpg
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "mobilenetv3_large_taco_clean.onnx"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess(image_path: Path) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(round(256 * h / w))
    else:
        new_h, new_w = 256, int(round(256 * w / h))
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left, top = (new_w - 224) // 2, (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (np.transpose(arr, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(arr, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Run TACO-Clean ONNX waste vs. clean inference.")
    parser.add_argument("image", type=Path, help="Path to an outdoor image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to ONNX model")
    parser.add_argument("--threshold", type=float, default=0.65, help="Waste probability threshold")
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    t0 = time.perf_counter()
    x = preprocess(args.image)
    logits = session.run(None, {input_name: x})[0][0]
    exp_l = np.exp(logits - np.max(logits))
    probs = exp_l / np.sum(exp_l)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    clean_prob, waste_prob = float(probs[0]), float(probs[1])
    is_waste = waste_prob >= args.threshold
    result = {
        "prediction": "WASTE" if is_waste else "CLEAN",
        "confidence": round(waste_prob if is_waste else clean_prob, 4),
        "waste_probability": round(waste_prob, 4),
        "clean_probability": round(clean_prob, 4),
        "threshold": args.threshold,
        "inference_time_ms": elapsed_ms,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
