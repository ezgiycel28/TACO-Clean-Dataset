"""Export fine-tuned MobileNetV3-Large PyTorch weights to ONNX and verify numerical parity."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision import models


def main():
    parser = argparse.ArgumentParser(description="Export MobileNetV3-Large to ONNX.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to .pt state_dict weights")
    parser.add_argument("--out", type=Path, default=Path("models/mobilenetv3_large_taco_clean.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=0.3, inplace=True)
    model.classifier[3] = nn.Linear(in_features, 2)

    state_dict = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx.checker.check_model(onnx.load(str(args.out)))

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    size_mb = round(args.out.stat().st_size / (1024 * 1024), 2)
    print(f"Exported {args.out} ({size_mb} MB) | Max abs diff vs PyTorch: {max_diff:.8f}")


if __name__ == "__main__":
    main()
