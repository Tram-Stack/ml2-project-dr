# ML2 – bàn giao từ Nhóm 1 (Thịnh), 20/12/2026

Gói này **không chứa nhãn APTOS, ảnh gốc hay checkpoint**. Nhãn ghép lúc chạy từ `train.csv` của cuộc thi (xem `code/common/io.py`).

## 1. Split (T-03, T-04): `splits/split_ids.csv`
- Cột: `image_id, group, split, touches_eyepacs` (không có cột grade; `common.io.load_ids()` tự ghép grade).
- 3.662 ảnh, chia 70/15/15 **theo nhóm ảnh gần trùng** (2.884 nhóm, pHash ≤ 6 và dHash ≤ 8), seed 42: **train 2.565 / val 549 / test 548**.
- Không nhóm nào nằm ở hai phía; tỉ lệ từng grade giữa các tập lệch ≤ 0,09 điểm %.
- `touches_eyepacs = True` (400 ảnh) là ảnh gần trùng với ảnh EyePACS mà checkpoint Stage 1 đã thấy khi pretrain; bảng cuối báo thêm kết quả khi bỏ các ảnh này.
- **Khác bảng phân công (2.524 / 569 / 569)**: không thủ tục chia theo nhóm chuẩn nào tái tạo được con số đó. Nhóm cần chốt dùng split này (khuyến nghị) hoặc gửi lại cách chia gốc.

| Split | G0 | G1 | G2 | G3 | G4 | Tổng |
|---|---|---|---|---|---|---|
| train | 1264 | 260 | 699 | 135 | 207 | 2565 |
| val | 271 | 55 | 150 | 29 | 44 | 549 |
| test | 270 | 55 | 150 | 29 | 44 | 548 |

## 2. Đặc trưng cho SVM và RF (T-09): `features/cnn_eyepacs.npy`
- Ma trận **3.662 × 2.560** (float32), mỗi dòng một ảnh, **thứ tự dòng = `features/cnn_eyepacs_ids.csv` = thứ tự `split_ids.csv`**.
- Trích từ B7 + CBAM Stage 1 (pretrain EyePACS, **đóng băng**): đầu ra CBAM → global average pooling → 2.560 chiều (đúng input của head Linear Stage 1). Ảnh qua `common/preprocess.py` (cắt viền, CLAHE, 600×600), 1 view, không augmentation.
- Kiểm tra toàn vẹn: `sha256sum -c cnn_eyepacs.npy.sha256`. Chi tiết trong `cnn_eyepacs_meta.json`.
- Ghi chú: chạy sẵn để **Phong duyệt** (T-09 là việc của Phong).

### Cách dùng cho Trâm (SVM) và Đạt (RF)
```python
import numpy as np, pandas as pd
X = np.load("features/cnn_eyepacs.npy")
ids = pd.read_csv("features/cnn_eyepacs_ids.csv")      # row, image_id
split = pd.read_csv("splits/split_ids.csv").set_index("image_id").loc[ids.image_id, "split"].values
```
Quy tắc trước gate (T-13 sẽ kiểm bằng `code/review/check_classical.py`):
1. `StandardScaler` **chỉ fit trên train**.
2. Chọn cấu hình theo **RMSE của điểm hồi quy trên val**; ngưỡng Nelder–Mead **chỉ fit trên val** (dùng `code/eval/thresholds.py` để mọi phương pháp cắt ngưỡng giống nhau).
3. **Không tính bất kỳ chỉ số nào trên test** (các hàm trong `code/eval/` sẽ từ chối test khi chưa mở gate).
4. Lưu: scaler, log các cấu hình đã thử (cột `val_rmse`, `selected`), và file dự đoán `preds/svm.csv` / `preds/rf.csv` với cột `image_id, split, true_grade, score, pred_grade` cho cả val và test, đúng thứ tự `split_ids.csv`. Kiểm tra bằng `python -m eval.check_preds --strict preds/svm.csv`.

## 3. Thống kê mô tả (T-05): `stats/`
Bảng CSV trong `stats/tables/` (phân bố grade, độ phân giải, độ sáng/tương phản trước và sau tiền xử lý), hình 300 dpi trong `stats/out/` (phân bố grade, độ phân giải, độ sáng, một ảnh mỗi grade).

## 4. Khung đánh giá (T-07) và công cụ gate (T-13, T-16, T-17): `code/`
QWK, accuracy, macro-F1, ma trận nhầm lẫn, RMSE, bootstrap CI 95 % (2.000 lần, seed 42), paired bootstrap; 122 unit test đạt. Gate và bảng cuối đã diễn tập trên nhãn giả; **gate chưa mở**.

## 5. Nhánh deep (T-08, chạy sẵn để Phong duyệt)
B7 + CBAM fine-tune từ checkpoint Stage 1 trên tập train mới; kết quả **trên val** ở mục cuối file này (nếu đã có). Test vẫn niêm phong.

## 6. Câu hỏi cho Phong (T-02, tiền xử lý)
Bản `common/preprocess.py` khớp từng pixel với bản gốc ProjectDR2026, nhưng: resize thẳng về 600×600 làm ảnh bị kéo giãn theo chiều dọc; ô CLAHE có kích thước khác nhau tùy độ phân giải; resize dùng bilinear thay vì INTER_AREA. Giữ nguyên như bản gốc cho tới khi Phong quyết.

## 7. Kết quả B7 + CBAM fine-tune (T-08) — chỉ trên VAL, test vẫn niêm phong
Epoch tốt nhất 16/20 (theo RMSE trên val). Ngưỡng Nelder–Mead fit trên val: 0,483 / 1,560 / 2,592 / 3,439. CI 95 % bootstrap theo nhóm ảnh gần trùng (2.000 lần, seed 42), n = 549.

| Chỉ số (val) | Giá trị | CI 95 % |
|---|---|---|
| QWK | 0,918 | 0,892 – 0,938 |
| Accuracy | 83,2 % | 79,2 – 86,8 % |
| Macro-F1 | 0,689 | 0,630 – 0,743 |
| RMSE (điểm liên tục) | 0,467 | 0,402 – 0,536 |

Chi phí (NVIDIA GB10, GPU dùng chung): 64,6 triệu tham số, 75,5 GFLOPs/ảnh 600×600; train 20 epoch = 7,1 giờ (~21 phút/epoch, batch hiệu dụng 16 = 2 × 8); dự đoán ~189 ms/ảnh (batch 1, tính cả tiền xử lý trên ảnh đã cache), ~159 ms phần mạng. Trích đặc trưng cho SVM/RF: ~183 ms/ảnh.
File dự đoán `preds/b7_finetune.csv` (val + test, test chưa chấm) nằm trên DGX, đã qua `check_preds --strict`; chưa đưa vào gói vì có nhãn — chia sẻ qua dataset Kaggle riêng tư theo quy ước nhóm.
