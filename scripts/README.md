# Script chạy trên server (Nhóm 1)

| Script | Việc | Cần | Ghi ra |
|---|---|---|---|
| `T09_cnn_features.py` | Trích đặc trưng CNN EyePACS cho 3,662 ảnh | `stage1_best.pth`, GPU, khoảng vài phút | `features/cnn_eyepacs.npy`, `results/T09_cnn_features.json` |
| `T08_finetune_b7.py` | Fine-tune B7 + CBAM trên train mới, 20 epoch | `stage1_best.pth`, GPU, vài giờ | `<out>/stage2_best.pth` (ở lại server), `preds/b7_finetune.csv`, `results/T08_*.csv/json` |

Hai script độc lập, chạy song song được (T-09 nhẹ, chạy trước để Nhóm 2 có đặc trưng sớm).

## Chuẩn bị (một lần)

```bash
cd ~/ml2-project-dr                                   # bản clone của repo trên server
pip install timm albumentations                       # torch đã có sẵn theo bản CUDA của server
export ML2_APTOS_DIR=/đường/dẫn/aptos2019-blindness-detection   # có train.csv và train_images/
```

## Chạy

```bash
cd ~/ml2-project-dr
CKPT=/đường/dẫn/Stage1_Pretrain_B7_CBAM/stage1_best.pth

# thử 10 ảnh trước (không ghi file)
python scripts/T09_cnn_features.py --checkpoint $CKPT --limit 10
# chạy thật
python scripts/T09_cnn_features.py --checkpoint $CKPT

# fine-tune: thử 1 epoch trên vài ảnh, rồi chạy thật trong tmux
python scripts/T08_finetune_b7.py --pretrain $CKPT --out /tmp/t08_test --subset 32 --epochs 1
python scripts/T08_finetune_b7.py --pretrain $CKPT --out ~/experiments/ML2_Stage2_B7_CBAM 2>&1 | tee results/T08_stdout.log
```

## Sau khi chạy xong

- `features/cnn_eyepacs.npy` và `preds/b7_finetune.csv`: tải lên dataset Kaggle `ml2-dr-shared` (New Version), không commit (có trong `.gitignore` hoặc chứa nhãn).
- `results/T09_cnn_features.json`, `results/T08_training_log.csv`, `results/T08_finetune.json`: commit lên repo (không chứa nhãn hay đường dẫn server).
- `stage2_best.pth` ở lại server.
- Không tự tính điểm trên tập test: việc đó là T-17 sau gate T-16 (`common.evaluate.results_table(split="test", allow_test=True)`).

## Kiểm tra checkpoint

`common.model.load_checkpoint` nạp với `strict=True`: nếu báo thiếu hoặc thừa khoá, checkpoint không phải B7 + CBAM (ví dụ nhầm `Archive/Stage1_Pretrain_B7`, bản không có CBAM). Checkpoint đúng nặng 260,126,472 byte.
