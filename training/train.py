import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.io import decode_jpeg, read_file
from torchvision.models import ResNet18_Weights, resnet18

DATA = Path(__file__).resolve().parent.parent / "data"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


class Charts(Dataset):
    def __init__(self, image_dir: Path, ids: np.ndarray, labels: np.ndarray):
        self.image_dir, self.ids, self.labels = image_dir, ids, labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, int]:
        img = decode_jpeg(read_file(str(self.image_dir / f"{self.ids[k]:06d}.jpg")))
        return img, int(self.labels[k])


def load_samples(interval: str, horizon: int) -> pd.DataFrame:
    """Load labels and add momentum features from the candles before each chart's last close."""
    s = pd.read_parquet(DATA / "charts" / interval / "labels.parquet")
    close = pd.read_parquet(DATA / f"btcusdt_{interval}.parquet")["close"].to_numpy()
    s["ret"] = s[f"ret_{horizon}"]
    s["up"] = (s["ret"] > 0).astype(int)
    for h in (1, 4):
        s[f"prev_{h}"] = close[s["id"]] / close[s["id"] - h] - 1
    return s


def loader(image_dir: Path, s: pd.DataFrame, batch: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(Charts(image_dir, s["id"].to_numpy(), s["up"].to_numpy()), batch_size=batch,
                      shuffle=shuffle, num_workers=workers, pin_memory=True, persistent_workers=True)


def build_model() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def to_input(img: torch.Tensor, device: str) -> torch.Tensor:
    img = img.to(device, non_blocking=True).float()
    return ((img - MEAN.to(device)) / STD.to(device)).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model: nn.Module, dl: DataLoader, device: str) -> tuple[np.ndarray, float]:
    """Return P(up) for every sample and the mean cross-entropy loss."""
    model.eval()
    probs, loss, n = [], 0.0, 0
    for img, y in dl:
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(to_input(img, device)).float()
        y = y.to(device)
        loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        probs.append(logits.softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(probs), loss / n


def accuracy(pred_up: np.ndarray, up: np.ndarray) -> dict:
    acc = float((pred_up == up).mean())
    return {"acc": round(acc, 4), "ci95": round(1.96 * np.sqrt(acc * (1 - acc) / len(up)), 4), "n": len(up)}


def evaluate(p_up: np.ndarray, s: pd.DataFrame, train_up_rate: float, k: float) -> dict:
    up = s["up"].to_numpy()
    conf = np.abs(p_up - 0.5)
    order = np.argsort(-conf)
    clear = (s["ret"].abs() >= k * s["vol"]).to_numpy()

    calibration = []
    for lo, hi in [(0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 1.01)]:
        m = (np.maximum(p_up, 1 - p_up) >= lo) & (np.maximum(p_up, 1 - p_up) < hi)
        if m.any():
            calibration.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(m.sum()),
                                "mean_conf": round(float(np.maximum(p_up, 1 - p_up)[m].mean()), 4),
                                "acc": round(float(((p_up[m] > 0.5) == up[m]).mean()), 4)})

    return {
        "model": accuracy(p_up > 0.5, up),
        "model_clear_moves_only": accuracy(p_up[clear] > 0.5, up[clear]),
        "baselines": {
            "always_up": accuracy(np.ones_like(up), up),
            "train_majority": accuracy(np.full_like(up, int(train_up_rate >= 0.5)), up),
            "momentum_1": accuracy((s["prev_1"] > 0).to_numpy(), up),
            "momentum_4": accuracy((s["prev_4"] > 0).to_numpy(), up),
            "reversal_1": accuracy((s["prev_1"] <= 0).to_numpy(), up),
            "reversal_4": accuracy((s["prev_4"] <= 0).to_numpy(), up),
        },
        "coverage": {f"top_{int(q * 100)}%": accuracy(p_up[order[:int(len(up) * q)]] > 0.5, up[order[:int(len(up) * q)]])
                     for q in (0.5, 0.3, 0.1)},
        "calibration": calibration,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--horizon", type=int, default=1, choices=[1, 4])
    parser.add_argument("--k", type=float, default=0.25, help="Drop training samples whose move is under k × volatility.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--test", action="store_true", help="Evaluate the saved model on the test split.")
    args = parser.parse_args()

    device = "cuda"
    torch.manual_seed(0)
    image_dir = DATA / "charts" / args.interval
    out = DATA / "models" / args.interval / f"h{args.horizon}_k{args.k}"
    out.mkdir(parents=True, exist_ok=True)

    s = load_samples(args.interval, args.horizon)
    train = s[(s["split"] == "train") & (s["ret"].abs() >= args.k * s["vol"])]
    val = s[s["split"] == "val"]
    model = build_model().to(device, memory_format=torch.channels_last)

    if args.test:
        test = s[s["split"] == "test"]
        model.load_state_dict(torch.load(out / "model.pt", map_location=device))
        p_up, _ = predict(model, loader(image_dir, test, args.batch, args.workers, False), device)
        metrics = evaluate(p_up, test, train["up"].mean(), args.k)
        (out / "metrics_test.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
        return

    train_dl = loader(image_dir, train, args.batch, args.workers, True)
    val_dl = loader(image_dir, val, args.batch, args.workers, False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(train_dl))
    print(f"train {len(train)} (up {train['up'].mean():.3f}), val {len(val)}")

    best, stale = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for img, y in train_dl:
            y = y.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(to_input(img, device)).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        p_up, val_loss = predict(model, val_dl, device)
        val_acc = ((p_up > 0.5) == val["up"].to_numpy()).mean()
        print(f"epoch {epoch}: train_loss {total / n:.4f}  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}", flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    p_up, _ = predict(model, val_dl, device)
    metrics = evaluate(p_up, val, train["up"].mean(), args.k)
    (out / "metrics_val.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"model": metrics["model"], "baselines": metrics["baselines"], "coverage": metrics["coverage"]}, indent=2))


if __name__ == "__main__":
    main()
