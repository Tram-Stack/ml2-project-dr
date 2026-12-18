"""T-08: fine-tune B7 + CBAM trên tập train mới, từ checkpoint Stage 1 (EyePACS).

Giữ cấu hình cũ: AdamW lr 2e-5 (weight decay 1e-5), cosine 20 epoch (eta_min 1e-6), SmoothL1, batch 16, fp16,
augmentation chỉ trên train (RandomResizedCrop 0.8–1, lật ngang/dọc, xoay 30°, color jitter).
Khác bản cũ, để so sánh công bằng với SVM / RF (docs/comparison.md):
  - train / val / test theo splits/ (không dùng train_folds.csv cũ);
  - chọn epoch theo RMSE trên val, 1 view, không TTA (bản cũ: QWK trên val với TTA 3 view);
  - ngưỡng Nelder–Mead fit một lần trên val của epoch đã chọn.

Đầu ra:
  <out>/stage2_best.pth                   checkpoint tốt nhất (KHÔNG commit, để trên server)
  preds/b7_finetune.csv                   điểm và độ dự đoán cho val + test (common.io.save_preds)
  results/T08_training_log.csv            mỗi epoch: train loss, val RMSE, val QWK (tham khảo), thời gian
  results/T08_finetune.json               cấu hình, epoch đã chọn, ngưỡng, thời gian train và dự đoán

Chạy trên server, từ thư mục gốc repo:
    export ML2_APTOS_DIR=/đường/dẫn/aptos2019-blindness-detection
    python scripts/T08_finetune_b7.py --pretrain /đường/dẫn/Stage1_Pretrain_B7_CBAM/stage1_best.pth \
        --out /đường/dẫn/experiments/ML2_Stage2_B7_CBAM
Thử nhanh (vài ảnh, 1 epoch, không ghi preds):
    python scripts/T08_finetune_b7.py --pretrain ... --out /tmp/t08_test --subset 32 --epochs 1
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.io import load_ids, save_preds                             # noqa: E402
from common.model import APTOSModel, load_checkpoint, to_tensor       # noqa: E402
from common.paths import WORK_DIR                                      # noqa: E402
from common.preprocess import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, load_preprocessed   # noqa: E402
from common.rounder import apply_thresholds, fit_thresholds, qwk      # noqa: E402

SEED = 42


def train_transforms(size=IMG_SIZE):
    return A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class APTOS(Dataset):
    def __init__(self, df, train):
        self.ids = df.image_id.tolist()
        self.y = df.grade.astype(np.float32).to_numpy()
        self.tf = train_transforms() if train else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = load_preprocessed(self.ids[i])                 # cắt viền, CLAHE, 600x600 (common/preprocess.py)
        x = self.tf(image=img)["image"] if self.tf else to_tensor(img)
        return x, torch.tensor(self.y[i])


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy().ravel())
    return np.concatenate(out)


def main(args):
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda" and not args.fp32
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = load_ids()
    parts = {s: ids[ids.split == s] for s in ["train", "val", "test"]}
    if args.subset:
        parts = {s: d.sample(min(args.subset, len(d)), random_state=SEED) for s, d in parts.items()}
    print({s: len(d) for s, d in parts.items()})

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(APTOS(parts["train"], True), batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(APTOS(parts["val"], False), batch_size=args.batch_size, shuffle=False, **kw)
    test_loader = DataLoader(APTOS(parts["test"], False), batch_size=args.batch_size, shuffle=False, **kw)

    if args.pretrain == "none":                                       # chỉ để thử code, không dùng cho kết quả
        model = APTOSModel(model_name=args.backbone, pretrained=False).to(device)
    else:
        model = load_checkpoint(args.pretrain, device=device, model_name=args.backbone)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    y_val = parts["val"].grade.to_numpy()

    log, best = [], {"rmse": np.inf}
    t_train = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        epoch_s = time.perf_counter() - t0

        s_val = predict(model, val_loader, device, amp)
        rmse = float(np.sqrt(np.mean((s_val - y_val) ** 2)))
        val_qwk = qwk(y_val, apply_thresholds(s_val, fit_thresholds(s_val, y_val)))   # tham khảo, không dùng để chọn
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rmse": rmse, "val_qwk_ref": val_qwk,
                    "lr": scheduler.get_last_lr()[0], "train_seconds": epoch_s})
        print(f"[{epoch:02d}/{args.epochs}] loss {log[-1]['train_loss']:.4f} | val RMSE {rmse:.4f} | "
              f"val QWK (tham khảo) {val_qwk:.4f} | {epoch_s:.0f} s", flush=True)
        if rmse < best["rmse"]:
            best = {"rmse": rmse, "epoch": epoch}
            torch.save(model.state_dict(), out_dir / "stage2_best.pth")
    train_total = time.perf_counter() - t_train

    # epoch tốt nhất → điểm val + test (1 view) → ngưỡng trên val → file dự đoán
    model = load_checkpoint(out_dir / "stage2_best.pth", device=device, model_name=args.backbone)
    s_val = predict(model, val_loader, device, amp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    s_test = predict(model, test_loader, device, amp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    test_s = time.perf_counter() - t0
    thr = fit_thresholds(s_val, y_val)
    preds = pd.concat([
        pd.DataFrame({"image_id": parts["val"].image_id, "split": "val", "true_grade": y_val, "score": s_val}),
        pd.DataFrame({"image_id": parts["test"].image_id, "split": "test", "true_grade": parts["test"].grade.to_numpy(),
                      "score": s_test})])
    preds["pred_grade"] = apply_thresholds(preds.score, thr)          # điểm trên test KHÔNG tính ở đây (chờ gate T-16)

    summary = {"pretrain": Path(args.pretrain).name, "backbone": args.backbone, "epochs": args.epochs,
               "batch_size": args.batch_size, "lr": args.lr, "fp16_autocast": amp, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "best_epoch": best["epoch"], "best_val_rmse": best["rmse"], "thresholds": thr.tolist(),
               "val_qwk_with_thresholds": qwk(y_val, apply_thresholds(s_val, thr)),
               "train_seconds_total": train_total, "test_ms_per_image": 1000 * test_s / len(s_test),
               "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"])}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.subset:
        print("Chế độ thử (--subset): không ghi preds/ và results/.")
        return
    save_preds("b7_finetune", preds)
    res = WORK_DIR / "results"
    res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(res / "T08_training_log.csv", index=False)
    (res / "T08_finetune.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Đã ghi preds/b7_finetune.csv, results/T08_training_log.csv, results/T08_finetune.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pretrain", required=True, help="stage1_best.pth (hoặc 'none' chỉ để thử code)")
    p.add_argument("--out", required=True, help="thư mục lưu stage2_best.pth (trên server, ngoài repo)")
    p.add_argument("--backbone", default="tf_efficientnet_b7_ns")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--subset", type=int, default=0, help="chỉ dùng N ảnh mỗi tập để thử code, không ghi kết quả")
    main(p.parse_args())
