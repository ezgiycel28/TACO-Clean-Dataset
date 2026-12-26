"""Fine-tune MobileNetV3-Large on TACO-Clean with anti-overfitting regularization.

Regularization techniques:
- RandomResizedCrop, RandomHorizontalFlip, RandomRotation(±15°), ColorJitter, RandomErasing(p=0.25)
- Classifier Dropout(p=0.3)
- AdamW with Weight Decay(1e-2)
- Label Smoothing(0.1)
- CosineAnnealingLR scheduler
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_transforms():
    return {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value="random"),
        ]),
        "val": transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }


def build_model(dropout_p: float = 0.3) -> nn.Module:
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=dropout_p, inplace=True)
    model.classifier[3] = nn.Linear(in_features, 2)
    return model


def compute_metrics(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    total = len(y_true)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MobileNetV3-Large on TACO-Clean.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset_cached"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    tf = build_transforms()
    train_ds = datasets.ImageFolder(args.data_dir / "train", tf["train"])
    val_ds = datasets.ImageFolder(args.data_dir / "val", tf["val"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    model = build_model(dropout_p=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_score, best_metrics, best_epoch = 0.0, None, 0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_recall": [], "val_f1": []}

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        scheduler.step()
        train_loss = running_loss / len(train_ds)

        model.eval()
        val_loss = 0.0
        preds_all, labels_all = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_loss += criterion(out, y).item() * x.size(0)
                preds_all.extend(out.argmax(dim=1).cpu().tolist())
                labels_all.extend(y.cpu().tolist())
        val_loss /= len(val_ds)
        m = compute_metrics(labels_all, preds_all)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(m["accuracy"])
        history["val_recall"].append(m["recall"])
        history["val_f1"].append(m["f1"])

        print(f"Epoch {ep:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Acc: {m['accuracy']}% | Prec: {m['precision']}% | Rec: {m['recall']}% | F1: {m['f1']}%")

        if (m["f1"] + m["recall"]) > best_score:
            best_score, best_metrics, best_epoch = m["f1"] + m["recall"], m, ep
            torch.save(model.state_dict(), args.out_dir / "best_finetuned_mobilenetv3.pt")

    summary = {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "total_time_sec": round(time.time() - t0, 1),
        "history": history,
    }
    (args.out_dir / "mobilenetv3_finetuned_history.json").write_text(json.dumps(summary, indent=2))
    print(f"Done! Best Epoch={best_epoch} | Metrics={best_metrics}")


if __name__ == "__main__":
    main()
