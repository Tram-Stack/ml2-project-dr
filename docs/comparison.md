# Thiết kế so sánh: SVM, RF và B7 fine-tune

Ba model được so sánh trên cùng dữ liệu, cùng đầu vào và cùng cách chấm điểm. Nhờ vậy, chênh lệch kết quả chỉ đến từ kỹ thuật.

- **SVM và RF** không nhìn ảnh trực tiếp. Chúng nhận vector 2560 chiều do B7 + CBAM (checkpoint Stage 1, pretrain EyePACS, đóng băng) trích ra.
- **B7 fine-tune** xuất phát từ đúng checkpoint đó và train tiếp cả mạng trên APTOS.

Câu hỏi chính: train tiếp cả mạng hơn việc chỉ học SVM hay RF trên đặc trưng có sẵn bao nhiêu QWK, và tốn thêm bao nhiêu chi phí?

## Điều kiện chung

| Điều kiện | Áp dụng giống nhau cho SVM, RF và B7 |
|---|---|
| Dữ liệu | Cùng `splits/` (train / val / test = 2,524 / 569 / 569), chia theo nhóm ảnh gần trùng. B7 fine-tune lại trên train này, không dùng kết quả của split cũ |
| Đầu vào | `common.preprocess.load_preprocessed` (cắt viền, CLAHE, 600×600), 1 view, không TTA |
| Đầu ra | Điểm hồi quy liên tục, cắt thành độ 0–4 bằng `common.rounder.fit_thresholds` fit trên val |
| Chọn cấu hình | Chỉ dùng val, theo RMSE của điểm hồi quy (không phụ thuộc ngưỡng). B7 chọn epoch có RMSE val thấp nhất |
| Đánh giá | Test mở một lần sau gate T-16: QWK (chính), accuracy, macro-F1, ma trận nhầm lẫn, khoảng tin cậy 95% bằng bootstrap, paired bootstrap cho từng cặp |
| Chi phí | Đo trên cùng một máy: thời gian train, thời gian dự đoán mỗi ảnh. Thời gian của SVM và RF tính cả bước B7 trích đặc trưng |

## Cấu hình thử

| Model | Cố định | Thử trên val | Số cấu hình |
|---|---|---|---|
| SVM | `StandardScaler` fit trên train → `SVR(kernel="rbf", gamma="scale")` | C ∈ {0.1, 1, 10, 100}, epsilon ∈ {0.1, 0.5} | 8 |
| RF | `RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)` | max_features ∈ {"sqrt", 0.1, 0.3}, min_samples_leaf ∈ {1, 5, 10} | 9 |
| B7 fine-tune | Cấu hình cũ: AdamW 2e-5, cosine, 20 epoch, SmoothL1, augmentation chỉ trên train | Epoch | 20 |

## Các bước cho SVM và RF (khung chạy chung, T-10)

1. `X = load_features("cnn_eyepacs")`, `ids = load_ids()`; tách `X_train`, `X_val`, `X_test` theo cột `split`.
2. Với mỗi cấu hình: fit trên train, tính RMSE trên val. Lưu bảng điểm val của mọi cấu hình vào `results/`.
3. Chọn cấu hình có RMSE val thấp nhất. Fit ngưỡng Nelder–Mead trên điểm val của cấu hình đó.
4. Dự đoán val và test, cắt ngưỡng, `save_preds("svm", df)` hoặc `save_preds("rf", df)`. Không tự tính điểm trên test.

Chỉ `model` khác nhau giữa SVM và RF; mọi bước khác dùng chung một code.

## Kết quả cuối

Một bảng 3 dòng (SVM, RF, B7 fine-tune) với các chỉ số và chi phí ở trên.
