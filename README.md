# ML2 Project · DR grading trên APTOS 2019

So sánh kỹ thuật cổ điển (đặc trưng thủ công, đặc trưng từ mask, đặc trưng CNN đóng băng + Ridge / SVR / RF / KNN / DT) với EfficientNet-B7 + CBAM fine-tune, trên cùng một tập test của APTOS 2019.

Phân công và tiến độ: doc **ML2 Project · Phân công công việc** (mỗi việc có mã T-xx).

## Ba nhóm

| Nhóm | Phần việc | Làm ở đâu |
|---|---|---|
| Nhóm 1 · Dữ liệu, deep và đánh giá | split, fine-tune B7, đặc trưng C và D, đánh giá trên test | server của lab (GPU) |
| Nhóm 2 · Nhánh cổ điển | đặc trưng A, B, M, 5 model cổ điển, nộp Kaggle | Kaggle Notebook (CPU) |
| Nhóm 3 · Báo cáo và thuyết trình | kiểm tra file dự đoán, hình, báo cáo, slide | Kaggle Notebook + Overleaf |

## Cấu trúc

```
common/           code dùng chung: paths.py, preprocess.py (T-02), rounder.py, io.py
splits/           all_ids.csv + train/val/test_ids.csv, make_splits.py (T-03, T-04)
manifests/        các cặp ảnh gần trùng, cặp APTOS gần trùng EyePACS
notebooks/        notebook theo mã việc: T11_handcrafted_features.ipynb, ...
features/         <A|B|C|D|M>.npy  (không commit, chia sẻ qua dataset Kaggle)
preds/            <tên model>.csv  (dự đoán val + test)
results/          bảng kết quả, bảng chi phí
figures/          hình cho báo cáo và slide
reference/old_b7/ kết quả B7 cũ trên fold 0 (chỉ để mô tả, KHÔNG dùng để so sánh)
kaggle/           cách tạo và cập nhật dataset Kaggle ml2-dr-shared
```

## Bắt đầu

1. Tạo tài khoản Kaggle, xác minh số điện thoại, vào cuộc thi **APTOS 2019 Blindness Detection** và bấm Join (chấp nhận luật) để dùng được ảnh và nộp bài muộn.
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
| File đặc trưng | `common.io.save_features("A", X, columns)`: kiểm tra số dòng, ghi kèm tên cột |
| File dự đoán | `common.io.save_preds("A_ridge", df)`: cột `image_id, split, true_grade, score, pred_grade`, đủ val và test |
| Tiền xử lý | Chỉ dùng `common.preprocess`, không tự viết lại |
| Ngưỡng | `common.rounder.fit_thresholds` chỉ fit trên val; áp một lần lên test |
| Tập test | Trước gate T-19 không ai tính hay xem điểm trên test. Chuẩn hoá, PCA, chọn feature chỉ fit trên train |
| Seed | 42 ở mọi nơi |
| Ghi chú bàn giao | Mỗi việc kỹ thuật kèm vài dòng trong `results/notes_Txx.md`: cấu hình, kết quả, hình đã dùng |

## Git

- Repo riêng tư. Mỗi việc một nhánh `Txx-ten-ngan`, xong thì mở pull request, người cùng nhóm duyệt.
- Không commit ảnh, checkpoint (`*.pth`), file đặc trưng (`*.npy`). Các file này đi qua dataset Kaggle hoặc ở lại server.
- Notebook: xoá output nặng (ảnh lớn) trước khi commit.
