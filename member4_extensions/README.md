# Member 4 — T12, T13, T15, T27

Gói bàn giao của Đỗ Trần Tuấn Đạt. Gồm mã, notebook chưa có output, hướng dẫn DGX, checklist và bản thảo T27. Báo cáo T27 có các số liệu validation tổng hợp để đối chiếu lần chạy; dữ liệu ảnh, nhãn, ma trận đặc trưng, checkpoint, tệp dự đoán và kết quả chạy thô không nằm trong ZIP.

## 1. Chuẩn bị

- Repo nhóm `ml2-project-dr`: https://github.com/Xx-Pumpkin-xX/ml2-project-dr. Dùng bản mới nhất đã có `common/`, `eval/`, `deep/`, `splits/split_ids.csv`, `requirements.txt`.
- Các thư mục `notebooks/`, `tools/` và `member4_extensions/` đã nằm sẵn trong repo. Khung chạy SVM/RF dùng chung là `classical/run.py`.
- Dữ liệu riêng tư `dr2027-kag-v1-02`: Version 6 hoặc bản mới hơn đã có `features/cnn_eyepacs.npy`, `cnn_eyepacs_ids.csv`, `handcrafted.npy`, `handcrafted_ids.csv`. Dùng APTOS 2019 với `train.csv` và `train_images/` theo quyền của nhóm. Không tự chia lại dữ liệu hoặc thay thứ tự ID.
- A là handcrafted, B là morphology, C là CNN ImageNet, D là frozen EyePACS CNN, M là metadata; A+B được ghép tự động. C và M cần lấy từ thành viên phụ trách trước khi chạy đủ 30 tổ hợp.

## 2. Cách dễ nhất: Kaggle

1. Tạo notebook riêng tư, upload `notebooks/T12_rf.ipynb` hoặc `member4_extensions/T13_T15_extension.ipynb` vào Kaggle. Attach APTOS 2019 Blindness Detection và dataset riêng tư của nhóm. CPU đủ cho các mô hình cổ điển. Nếu dataset đổi tên, sửa điều kiện dò tên trong cell đầu.
2. T12: Run All. Kiểm tra 9 cấu hình, duy nhất 1 selected, 5 file đầu ra và `check_preds --strict: OK`. Output trong `/kaggle/working/T12`.
3. T13/T15: chạy các cell đến khi trích xuất B và xem overlay trên ảnh train. Kiểm tra chất lượng mask. Tiếp tục D_extra rồi chạy A/B/A+B và cell kiểm tra đóng ZIP. Notebook phải in 18 tổ hợp mới, B shape `(3662, 11)`, 12 overlay train. Hai kết quả D (SVR/RF) của nhóm được dùng đối chiếu riêng.
4. Save Version với output riêng tư. Giữ các file dự đoán trong storage riêng tư; không chạy test metrics hoặc mở gate.

## 3. Nếu chạy bằng Git Bash hoặc Linux

Từ thư mục gốc repo nhóm (thay các đường dẫn mẫu bằng dữ liệu thực). Python 3.10+.

```bash
python -m pip install -r requirements.txt
export ML2G_APTOS_LABELS_CSV=/path/to/APTOS/train.csv
export ML2G_APTOS_IMAGE_DIR=/path/to/APTOS/train_images
SHARED=/path/to/ml2-dr-shared
OUT=/path/to/private/member4_run
mkdir -p "$OUT"

# T12 - RF
python classical/run.py rf --features "$SHARED/features/cnn_eyepacs.npy" --out "$OUT/T12"

# T13 - morphology B
python member4_extensions/extract_B.py --repo . --out "$OUT/B" --qc-train 12

# T15 - A, B, A+B (5 models per set)
python member4_extensions/run_T15.py --repo . --out "$OUT/T15_AB" \
  --feature A "$SHARED/features/handcrafted.npy" "$SHARED/features/handcrafted_ids.csv" \
  --feature B "$OUT/B/B.npy" "$OUT/B/B_ids.csv" --sets A B A+B

# D - supplement 3 models; reuse group SVM and RF results
python member4_extensions/run_T15.py --repo . --out "$OUT/T15_D" \
  --feature D "$SHARED/features/cnn_eyepacs.npy" "$SHARED/features/cnn_eyepacs_ids.csv" \
  --methods ridge knn dt
```

T13/T15 yêu cầu thư mục output của từng lệnh chưa tồn tại. Nếu chạy lại, chọn đường dẫn mới. Đánh giá B qua overlay trước khi diễn giải kết quả. Nếu cần full grid sau khi C/M có sẵn, xem `python member4_extensions/run_T15.py --help` và bổ sung `--feature C ...` / `--feature M ...`, `--sets A B C D M A+B`.

## 4. Checklist file bàn giao T12

| Đường dẫn trong output T12 | Nội dung |
|---|---|
| `preds/rf.csv` | Scores và predicted grades theo split |
| `preds/rf.thresholds.json` | Ngưỡng fit trên validation |
| `results/rf_grid.csv` | 9 cấu hình RF |
| `results/rf_scaler.joblib` | Scaler fit trên train |
| `results/rf_cost.csv` | Thời gian chạy trên máy hiện tại |

Khi nhóm cần cập nhật dataset, `tools/package_t12.py` sao chép bản dataset đã giải nén và thay đúng 5 file RF, bảo toàn SVM và các tệp khác. Tùy chọn `--base-v3` là tên lịch sử của script; dùng bản private hiện tại có thư mục gốc `ml2-dr-shared`. Output phải là đường dẫn mới có tên `ml2-dr-shared.zip`, bên ngoài thư mục base. Chỉ upload khi nhóm thống nhất.

```bash
python tools/package_t12.py --base-v3 "$SHARED" --rf-output "$OUT/T12" --output "$OUT/ml2-dr-shared.zip"
```

## 5. DGX và T27

- Phong: dùng `member4_extensions/HUONG_DAN_PHONG_DGX.md`; cấu hình DGX của nhóm và thư mục shared có đủ grid SVM/RF. Benchmark thực sự trên DGX vẫn cần chạy. Script đo ba mô hình ở batch 1 trên validation và bao gồm CNN extraction cho RF/SVM.
- Người review: đối chiếu `member4_extensions/T13_RF_checklist.md`. Checklist ghi trạng thái tự kiểm tra, phép đo GPU và sign-off độc lập còn chờ.
- T27: `member4_extensions/T27_report.md` là bản thảo đầy đủ, có preprocessing, phương pháp B, kết quả validation đã có và giới hạn của mask. Dùng kết quả thu được để đối chiếu/cập nhật báo cáo.

**Gate:** mọi lựa chọn hyperparameter, threshold và metric trong pipeline này thuộc train/validation. Có thể xuất dự đoán held-out theo quy trình nhóm, nhưng không tính metric test trước khi gate được mở.
