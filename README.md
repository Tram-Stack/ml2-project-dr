# ML2 Project · DR grading trên APTOS 2019

So sánh SVM và Random Forest (trên đặc trưng CNN EyePACS đóng băng) với EfficientNet-B7 + CBAM fine-tune, trên cùng split, cùng đầu vào và cùng cách đánh giá. Chi tiết: `docs/comparison.md`.

Phân công và tiến độ: doc **ML2 Project · Phân công công việc** (mỗi việc có mã T-xx).

## Ba nhóm

| Nhóm | Phần việc | Làm ở đâu |
|---|---|---|
| Nhóm 1 · Dữ liệu, deep và đánh giá | split, fine-tune B7, trích đặc trưng CNN EyePACS, đánh giá trên test | server của lab (GPU) |
| Nhóm 2 · Nhánh cổ điển | khung chạy chung, SVM, RF | Kaggle Notebook (CPU) |
| Nhóm 3 · Báo cáo và thuyết trình | kiểm tra file dự đoán, hình, báo cáo, slide | Kaggle Notebook + Overleaf |

## Cấu trúc

```
common/           code dùng chung: paths.py, preprocess.py (T-02), rounder.py, io.py
splits/           all_ids.csv + train/val/test_ids.csv, make_splits.py (T-03, T-04)
manifests/        các cặp ảnh gần trùng, cặp APTOS gần trùng EyePACS
docs/             comparison.md: thiết kế so sánh, cấu hình SVM và RF
notebooks/        notebook theo mã việc: T10_classical_runner.ipynb, ...
features/         cnn_eyepacs.npy (3,662 × 2560)
                  (không commit, chia sẻ qua dataset Kaggle)
preds/            svm.csv, rf.csv, b7_finetune.csv (dự đoán val + test)
results/          bảng kết quả, bảng chi phí
figures/          hình cho báo cáo và slide
reference/old_b7/ kết quả B7 cũ trên fold 0 (chỉ để mô tả, KHÔNG dùng để so sánh)
kaggle/           cách tạo và cập nhật dataset Kaggle ml2-dr-shared
```

## Bắt đầu

1. Tạo tài khoản Kaggle, xác minh số điện thoại, vào cuộc thi **APTOS 2019 Blindness Detection** và bấm Join (chấp nhận luật) để dùng được ảnh.
2. Mở notebook mới trên Kaggle → Add Input: cuộc thi `aptos2019-blindness-detection` và dataset `ml2-dr-shared` (người tạo dataset thêm bạn làm collaborator).
3. Chạy `notebooks/00_setup_check.ipynb`: phải thấy 3,662 ảnh và 5 ảnh mẫu trước và sau tiền xử lý.
4. Trong notebook của mình, đầu file luôn có:

```python
import sys
sys.path.insert(0, "/kaggle/input/ml2-dr-shared")
from common.preprocess import load_preprocessed
from common.io import load_ids, save_features, save_preds
```

## Quy ước

| Nội dung | Quy ước |
|---|---|
| Thứ tự ảnh | Theo `splits/all_ids.csv` (3,662 dòng). Mọi file đặc trưng giữ đúng thứ tự này |
| File đặc trưng | `common.io.load_features("cnn_eyepacs")`; chỉ Nhóm 1 ghi file này (T-09) |
| File dự đoán | `common.io.save_preds("svm", df)`: cột `image_id, split, true_grade, score, pred_grade`, đủ val và test |
| Tiền xử lý | Chỉ dùng `common.preprocess`, không tự viết lại |
| Ngưỡng | `common.rounder.fit_thresholds` chỉ fit trên val; áp một lần lên test |
| Tập test | Trước gate T-16 không ai tính hay xem điểm trên test. Chuẩn hoá chỉ fit trên train; cấu hình chọn theo RMSE trên val |
| Seed | 42 ở mọi nơi |
| Ghi chú bàn giao | Mỗi việc kỹ thuật kèm vài dòng trong `results/notes_Txx.md`: cấu hình, kết quả, hình đã dùng |

## Git

- Repo riêng tư. Mỗi việc một nhánh `Txx-ten-ngan`, xong thì mở pull request, người cùng nhóm duyệt.
- Không commit ảnh, checkpoint (`*.pth`), file đặc trưng (`*.npy`). Các file này đi qua dataset Kaggle hoặc ở lại server.
- Notebook: xoá output nặng (ảnh lớn) trước khi commit.
