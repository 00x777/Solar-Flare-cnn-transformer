"""Train CNN–Transformer on SDOML with GOES labels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Subset

from solar_flare.dataset import SDOMLSequenceDataset
from solar_flare.evaluate import compute_solar_metrics, find_best_tss_threshold
from solar_flare.model import CNNTransformerClassifier
from solar_flare.splits import chronological_masks


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


@torch.no_grad()
def run_eval(model, loader, device, max_batches: int | None = None) -> tuple[list, list]:
    model.eval()
    ys, ps = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device)
        logits = model(x)
        prob = torch.sigmoid(logits).cpu().numpy()
        ys.extend(y.numpy().tolist())
        ps.extend(prob.tolist())
    return ys, ps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])

    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    full = SDOMLSequenceDataset(
        s3_path=cfg["s3_path"],
        years=cfg["years"],
        channels=cfg["channels"],
        sequence_length=cfg["sequence_length"],
        cadence_minutes=cfg["cadence_minutes"],
        horizon_hours=cfg["horizon_hours"],
        goes_cache_dir=cfg["goes"]["cache_dir"],
        goes_base_url=cfg["goes"].get("base_url"),
    )
    train_m, val_m, test_m = chronological_masks(
        full.frame_times, cfg["split"]["train_end"], cfg["split"]["val_end"]
    )
    train_idx = train_m[train_m].index.tolist()
    val_idx = val_m[val_m].index.tolist()
    test_idx = test_m[test_m].index.tolist()
    print(f"Samples train/val/test: {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")

    train_ds = Subset(full, train_idx)
    val_ds = Subset(full, val_idx)
    test_ds = Subset(full, test_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
    )

    y_train = [full[i][1].item() for i in train_idx[:500]]
    pos = sum(y_train)
    neg = len(y_train) - pos
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    print(f"Train positive rate (sample): {pos / len(y_train):.4f}")

    model = CNNTransformerClassifier(
        in_channels=len(cfg["channels"]),
        seq_len=cfg["sequence_length"],
        d_model=cfg["model"]["d_model"],
        nhead=cfg["model"]["nhead"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["train"]["learning_rate"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    best_val_tss = -1.0
    best_path = ckpt_dir / "best.pt"

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch_idx, (x, y) in enumerate(train_loader):
            if batch_idx >= cfg["train"]["max_train_batches"]:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)

        y_val, p_val = run_eval(
            model, val_loader, device, max_batches=cfg["train"]["max_val_batches"]
        )
        best_t, best_tss = find_best_tss_threshold(y_val, p_val)
        print(f"Epoch {epoch} loss={avg_loss:.4f} val_best_TSS={best_tss:.4f} @ t={best_t:.2f}")

        if best_tss > best_val_tss:
            best_val_tss = best_tss
            torch.save(model.state_dict(), best_path)

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
    y_val, p_val = run_eval(model, val_loader, device, max_batches=cfg["train"]["max_val_batches"])
    threshold, _ = find_best_tss_threshold(y_val, p_val)
    y_test, p_test = run_eval(model, test_loader, device, max_batches=cfg["train"]["max_val_batches"])
    test_metrics = compute_solar_metrics(y_test, p_test, threshold=threshold)

    out = {
        "val_best_tss": best_val_tss,
        "test_threshold_from_val": threshold,
        "test_metrics": test_metrics,
        "config": str(args.config),
    }
    metrics_path = Path("docs/RESULTS.json")
    metrics_path.parent.mkdir(exist_ok=True)
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Test metrics:", test_metrics)
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()