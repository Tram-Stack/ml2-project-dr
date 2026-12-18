"""T-09: trích đặc trưng CNN EyePACS cho cả 3,662 ảnh APTOS.

Nạp checkpoint Stage 1 (B7 + CBAM, pretrain EyePACS), model.eval(), không train.
Mỗi ảnh: common.preprocess (cắt viền, CLAHE, 600x600) → chuẩn hoá ImageNet → 1 view → vector 2560 sau CBAM + GAP.
Ghi features/cnn_eyepacs.npy (3662 x 2560, float32) theo đúng thứ tự splits/all_ids.csv,
và results/T09_cnn_features.json (checkpoint, thời gian, thiết bị) cho bảng chi phí T-18.

Chạy trên server, từ thư mục gốc repo:
    export ML2_APTOS_DIR=/đường/dẫn/aptos2019-blindness-detection     # có train_images/ và train.csv
    python scripts/T09_cnn_features.py --checkpoint /đường/dẫn/Stage1_Pretrain_B7_CBAM/stage1_best.pth

Thử nhanh trước (10 ảnh, không ghi file đặc trưng):
    python scripts/T09_cnn_features.py --checkpoint ... --limit 10
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.io import load_ids, save_features                          # noqa: E402
from common.model import load_checkpoint, to_tensor                    # noqa: E402
from common.paths import WORK_DIR                                      # noqa: E402
from common.preprocess import load_preprocessed                        # noqa: E402


class Images(Dataset):
    def __init__(self, image_ids):
        self.ids = list(image_ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return to_tensor(load_preprocessed(self.ids[i]))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def main(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ids = load_ids(with_labels=False).image_id
    if args.limit:
        ids = ids.iloc[: args.limit]

    model = load_checkpoint(args.checkpoint, device=device, model_name=args.backbone).eval()
    loader = DataLoader(Images(ids), batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    use_amp = device.type == "cuda" and not args.fp32

    feats, scores = [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k, x in enumerate(loader):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z = model.embed(x)
            s = model.head(z)
        feats.append(z.float().cpu().numpy())
        scores.append(s.float().cpu().numpy().ravel())
        if k % 20 == 0:
            print(f"  {min((k + 1) * args.batch_size, len(ids))}/{len(ids)} ảnh", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    X = np.concatenate(feats).astype(np.float32)
    assert X.shape == (len(ids), model.encoder.num_features), X.shape          # 2560 với B7
    assert np.isfinite(X).all(), "có giá trị NaN/inf trong đặc trưng"
    print(f"Xong {X.shape} trong {elapsed:.1f} s ({1000 * elapsed / len(ids):.1f} ms/ảnh, gồm đọc và tiền xử lý ảnh)")

    meta = {"checkpoint": Path(args.checkpoint).name, "checkpoint_sha256": sha256(args.checkpoint),
            "backbone": args.backbone, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "fp16_autocast": use_amp, "batch_size": args.batch_size, "images": len(ids),
            "seconds_total": elapsed, "ms_per_image": 1000 * elapsed / len(ids),
            "feature_mean": float(X.mean()), "feature_std": float(X.std()),
            "stage1_head_score_mean": float(np.concatenate(scores).mean())}

    if args.limit:
        print("Chế độ thử (--limit): không ghi file đặc trưng.")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return
    save_features("cnn_eyepacs", X)
    out = WORK_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "T09_cnn_features.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Đã ghi features/cnn_eyepacs.npy và results/T09_cnn_features.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="stage1_best.pth (B7 + CBAM, pretrain EyePACS)")
    p.add_argument("--backbone", default="tf_efficientnet_b7_ns")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="cuda hoặc cpu (mặc định: cuda nếu có)")
    p.add_argument("--fp32", action="store_true", help="tắt fp16 autocast trên GPU")
    p.add_argument("--limit", type=int, default=0, help="chỉ chạy N ảnh đầu để thử, không ghi file")
    main(p.parse_args())
