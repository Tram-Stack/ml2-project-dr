# Báo cáo phần dữ liệu và đánh giá (T-03, T-04, T-05, T-07; công cụ T-13/T-16/T-17)

Người phụ trách: Thịnh. Ngày 20/12/2026. Mọi con số dưới đây lấy từ các file do script sinh ra
(`splits/split_report.json`, `splits/split_summary.csv`, `stats/tables/*.csv`, `common/PREPROCESS_VERIFY.json`).

## 1. Tóm tắt

- Split 70/15/15 theo nhóm ảnh gần trùng lặp, seed 42: **train 2.565 / val 549 / test 548** (3.662 ảnh).
  Con số trên bảng công việc (2.524 / 569 / 569) **không tái tạo được** bằng các thủ tục chuẩn đã thử; chênh lệch +41 / −20 / −21 ảnh. Thủ tục của chúng tôi được ghi rõ và tất định.
- Mọi kiểm tra split đều đạt: không nhóm nào nằm ở hai split, đủ 5 mức độ ở mỗi split, tỉ lệ từng grade lệch so với toàn bộ dữ liệu tối đa 0,09 điểm phần trăm.
- Tiền xử lý `common/preprocess.py` cho kết quả **giống từng pixel** với pipeline tham chiếu của nhóm trên 20/20 ảnh. Đã cache sẵn 3.662 ảnh 600×600 (kiểm tra lại 3.662/3.662 giống hệt).
- Khung đánh giá `eval/` có 122 unit test (so với sklearn và các trường hợp tổng hợp), tất cả đạt. Tập test bị **khóa**: mọi lệnh tính metric đều từ chối split test khi chưa có `gate/OPENED.json`.
- Công cụ gate (T-16) và bảng kết quả cuối (T-17) đã được diễn tập trọn vẹn trên **nhãn giả** (không đọc nhãn test thật). Gate **chưa được mở**.

## 2. Đã xây dựng gì

| Thành phần | File | Ghi chú |
|---|---|---|
| Truy cập dữ liệu | `common/io.py` | `load_ids()` đọc `splits/all_ids.csv` và ghép nhãn từ `train.csv` của cuộc thi lúc chạy; đường dẫn lấy từ biến môi trường `ML2G_<KEY>` hoặc `local_paths.json` (không track) |
| Tiền xử lý | `common/preprocess.py` | cắt viền đen (gray > 7) → CLAHE trên kênh L của LAB (clip 2,0, lưới 8×8) → resize 600×600 bilinear → RGB uint8. **Bản tham chiếu, chờ Phong duyệt ở T-02** |
| Cache | `common/build_cache.py` | `cache/pre600/<id>.png` (PNG không mất dữ liệu) + `MANIFEST.csv`; chạy song song 14 tiến trình, 55 giây |
| Split | `splits/make_split.py` | sinh `all_ids.csv` (có nhãn, không track), `split_ids.csv` (không nhãn, track), `split_report.json`, `split_summary.csv`, `READY` |
| Thống kê | `stats/make_stats.py`, `stats/style.py` | bảng CSV trong `stats/tables/`, hình 300 dpi trong `stats/out/` (không track vì có ảnh võng mạc) |
| Metric | `eval/metrics.py` | QWK, accuracy, macro-F1, ma trận nhầm lẫn, RMSE của điểm liên tục |
| Bootstrap | `eval/bootstrap.py` | CI 95% percentile, 2.000 lần, seed 42; tùy chọn lấy mẫu theo nhóm gần trùng; bootstrap ghép cặp với p-value hai phía |
| Ngưỡng | `eval/thresholds.py` | Nelder–Mead tối đa QWK, khởi tạo 0,5/1,5/2,5/3,5, chỉ fit trên val, ngưỡng luôn đơn điệu |
| Kiểm tra preds | `eval/check_preds.py` | cột, đủ val+test đúng thứ tự `all_ids`, điểm hữu hạn, `pred_grade` khớp ngưỡng |
| Khóa test | `eval/gate.py` | `SealedTestError` nếu chấm test trước gate; sau gate, file preds phải trùng sha256 đã khóa |
| T-13 | `review/classical_checklist.md`, `review/check_classical.py` | kiểm tra scaler chỉ fit trên train, chọn cấu hình và ngưỡng chỉ trên val, không đọc nhãn test |
| T-16 | `gate/open_gate.py`, `gate/protocol.json` | ghi `OPENED.json` (sha256 các file preds, hash giao thức, thời điểm); từ chối nếu có file preds lỗi |
| T-17 | `eval/final_table.py` | bảng 3 dòng + dòng mở rộng, CI, bootstrap ghép cặp, ma trận nhầm lẫn; chỉ chạy sau gate |
| Diễn tập | `tools/rehearse_gate.py` | chạy toàn bộ T-16/T-17 trên nhãn giả trong thư mục tạm |

## 3. Cách chạy

Chạy trong thư mục `ML2G/` với môi trường Python có sẵn của dự án (numpy, pandas, opencv, sklearn, scipy, matplotlib, pytest đều có):

```
python -m splits.make_split
python -m tools.verify_preprocess
python -m common.build_cache --verify
python -m stats.make_stats
python -m pytest -q tests
```

Cho mỗi phương pháp (sau khi có `preds/<m>.csv` gồm các cột `image_id, split, true_grade, score, pred_grade`):

```
python -m eval.thresholds preds/<m>.csv --write --apply
python -m eval.check_preds --strict preds/<m>.csv
python -m eval.metrics preds/<m>.csv --split val
python -m eval.bootstrap preds/<a>.csv --vs preds/<b>.csv --split val
```

Gate và bảng cuối (chỉ khi cả nhóm đồng ý; điền tên file preds vào `gate/protocol.json` và commit trước):

```
python -m gate.open_gate --dry-run
python -m gate.open_gate --confirm "OPEN TEST ONCE"
python -m eval.final_table
```

## 4. Split (T-03, T-04)

**Nhóm gần trùng lặp (T-03).** Dùng lại kết quả có sẵn của nhánh KAG: pHash ≤ 6 VÀ dHash ≤ 8 trên cùng một biến thể ảnh FIX2, hợp nhất bắc cầu. Không tính lại; script chỉ kiểm chứng: sha256 các manifest khớp với `split_report.json` của KAG, phân hoạch trong `groups.csv` trùng với các thành phần liên thông của `duplicate_edges.csv`, cờ nhãn mâu thuẫn khớp. Kết quả: 2.884 nhóm, 225 nhóm có từ 2 ảnh trở lên, 61 nhóm có nhãn mâu thuẫn (603 ảnh). `touches_eyepacs` = ảnh có cạnh gần trùng với EyePACS trong `aptos_eyepacs_edges.csv`: 400 ảnh (143 nhóm).

**Thuật toán chia (T-04).** Phiên bản có trọng số của StratifiedGroupKFold, seed 42:
1. Mỗi nhóm có histogram 5 grade; nhóm có nhãn mâu thuẫn luôn đi cùng nhau.
2. Thứ tự nhóm: sắp theo id, hoán vị bằng `numpy.random.RandomState(42).permutation`, rồi sắp ổn định theo độ lệch chuẩn histogram giảm dần (đúng thứ tự của sklearn StratifiedGroupKFold với `shuffle=True`).
3. Lần lượt gán mỗi nhóm vào split làm nhỏ nhất trung bình theo grade của độ lệch chuẩn (giữa các split) của tỉ lệ lấp đầy so với mục tiêu `C[s,c] / (f_s · n_c)`, với f = 0,70/0,15/0,15. Khi f bằng nhau, tiêu chí này chính là tiêu chí của sklearn. Hòa thì chọn split đang lấp đầy ít hơn, rồi theo thứ tự train, val, test.

**Số lượng (`splits/split_summary.csv`).**

| split | ảnh | % | nhóm | grade 0 | 1 | 2 | 3 | 4 | touches_eyepacs | nhóm mâu thuẫn (ảnh) |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 2.565 | 70,04 | 1.976 | 1.264 | 260 | 699 | 135 | 207 | 335 | 41 (553) |
| val | 549 | 14,99 | 452 | 271 | 55 | 150 | 29 | 44 | 27 | 10 (26) |
| test | 548 | 14,96 | 456 | 270 | 55 | 150 | 29 | 44 | 38 | 10 (24) |
| tổng | 3.662 | 100 | 2.884 | 1.805 | 370 | 999 | 193 | 295 | 400 | 61 (603) |

**Kiểm tra (tất cả đạt):** id duy nhất và đủ 3.662; không nhóm nào trải trên hai split; mỗi split đủ 5 grade; kích thước mỗi split lệch < 1% so với 70/15/15; tỉ lệ grade lệch tối đa 0,09 điểm %; chạy lại cho kết quả giống hệt; nhãn trong manifest KAG trùng `train.csv`.

**So với bảng công việc.** Đã thử GroupShuffleSplit (0,3 rồi 0,5; hoặc 0,15 rồi 0,15/0,85), `train_test_split` trên nhóm (có/không phân tầng theo grade max/mode/first), StratifiedGroupKFold một tầng (k = 5…40, mọi tổ hợp fold) và hai tầng (k₁ = 4…11, k₂ = 3…11): **không cách nào cho đúng 2.524/569/569**. Nguyên nhân chính: hai nhóm khổng lồ 282 và 182 ảnh (12,7% dữ liệu) — để val và test cùng có 569 ảnh thì thủ tục gốc phải khác (hoặc dùng cách nhóm khác). Cần người viết bảng cho biết thủ tục gốc nếu muốn khớp chính xác; nếu không, đề nghị nhóm chấp nhận 2.565/549/548.

**Pool 542 ảnh của dự án DR.** Tìm thấy danh sách 542 id APTOS trong `KAG3/fast/calibration/aptos_pool.csv` (cùng tập id với `LESX/inputs/aptos_pool.csv` và `KAG4/results/decoders/cohort.csv`). Với split của chúng tôi, pool chia thành **381 / 74 / 87** (bảng ghi 342 / 99 / 101), nên con số trên bảng cũng không tái tạo được — thêm một dấu hiệu là bảng dùng một split khác. Ranh giới vẫn giữ nguyên: không đánh giá mô hình ML2 trên pool này cho dự án DR, và không đưa kết quả DR trên pool vào báo cáo ML2. Danh sách id pool được lưu (không track) tại `splits/source/dr_pool_542_ids.csv`.

## 5. Thống kê mô tả (T-05)

- **Phân bố grade:** 49,3% grade 0, 10,1% grade 1, 27,3% grade 2, 5,3% grade 3, 8,1% grade 4; giống nhau ở cả ba split (hình `stats/out/grade_distribution.png`).
- **Độ phân giải gốc:** 17 kích thước; rộng 474–4.288 px (trung vị 2.144), cao 358–2.848 px (trung vị 1.536). Phổ biến nhất 1050×1050 (974 ảnh, 26,6%), 2416×1736 (17,4%), 2588×1958 (14,6%), 3216×2136 (11,2%), 2048×1536 (9,6%), 819×614 (7,8%).
- **Cắt viền:** chiều rộng bị cắt ở 57,4% ảnh, chiều cao ở 20,2%; tỉ lệ rộng/cao trung vị sau khi cắt là 1,24, nên resize về 600×600 kéo giãn đĩa võng mạc theo chiều dọc (thấy rõ trong `examples_per_grade.png`).
- **Độ sáng** (trung bình mức xám trong vùng võng mạc, gray > 7): trước 87,4 ± 20,9 (p5–p95: 48,9–116,4), sau 89,4 ± 15,1 (62,4–111,9) — độ sáng đồng đều hơn giữa các ảnh.
- **Độ tương phản** (độ lệch chuẩn mức xám trong vùng võng mạc): trước 18,0 (trung vị 16,9), sau 31,2 (trung vị 30,8) — CLAHE gần như tăng gấp đôi độ tương phản.
- Bảng theo split và theo grade: `stats/tables/brightness_contrast.csv`; ảnh minh họa mỗi grade (gốc + đã xử lý) chọn bằng seed 42 từ train: `stats/out/example_images.csv` (không track vì chứa nhãn).

## 6. Khung đánh giá (T-07)

- QWK và ma trận nhầm lẫn luôn dùng nhãn cố định 0–4 (bằng `cohen_kappa_score(weights="quadratic", labels=[0..4])`); macro-F1 lấy trung bình trên các nhãn có mặt trong `y_true ∪ y_pred` (mặc định của sklearn, chia 0 tính là 0); RMSE dùng điểm liên tục trước khi cắt ngưỡng.
- Bootstrap: CI 95% percentile, B = 2.000, `numpy.random.default_rng(42)`; ngưỡng cố định (không fit lại trong bootstrap); tùy chọn lấy mẫu theo nhóm gần trùng. Bootstrap ghép cặp: hai phương pháp được chấm trên cùng mẫu ảnh ở mỗi lần, p = min(1, 2·min((#{d*≤0}+1)/(B+1), (#{d*≥0}+1)/(B+1))).
- Ngưỡng: `scipy.optimize.minimize(method="Nelder-Mead")` với tùy chọn mặc định; grade = số ngưỡng ≤ điểm.
- `check_preds` không tính metric nên được phép chạy trước gate. Nếu có file `preds/<m>.thresholds.json` thì `pred_grade` phải khớp file này và ngưỡng phải trùng với việc fit lại trên val (`--strict`).
- Unit test: 122 test đạt (`tests/`), gồm so sánh với sklearn trên 103 trường hợp ngẫu nhiên và trường hợp thiếu lớp, kiểm tra khóa test trước/sau gate, file preds bị sửa sau gate.

## 7. Công cụ T-13 / T-16 / T-17 (chưa chạy gate)

- `review/check_classical.py` cần: file preds, `features/cnn_eyepacs.npy`, file scaler đã lưu (joblib/pickle), file log lưới cấu hình có cột siêu tham số + `val_rmse` + `selected`, và mã nguồn huấn luyện. Kiểm tra runtime (scaler = thống kê của đúng 2.565 dòng train; cấu hình chọn = argmin RMSE val; đủ lưới của bảng; RMSE val khớp file preds) và kiểm tra tĩnh (fit scaler trên val/test/all, GridSearchCV/KFold, metric hoặc nhãn đi cùng chữ "test").
- `gate/open_gate.py`: chỉ mở một lần (`open(..., "x")`), yêu cầu `--confirm "OPEN TEST ONCE"`, các file giao thức phải được commit sạch trong git, mọi file preds phải qua `check_preds --strict`.
- `eval/final_table.py`: từ chối nếu hash giao thức hoặc file preds đã thay đổi sau gate. Xuất `main_table.csv`, `extension_table.csv`, `paired.csv`, `sensitivity_no_eyepacs.csv`, `confusion_<m>.csv`, `confusion_matrices.png`, `final_table.md`.
- Diễn tập `python -m tools.rehearse_gate` đạt: từ chối test trước gate, dry run, bắt buộc cờ xác nhận, chỉ mở một lần, bảng cuối chạy được, file preds bị sửa sau gate bị từ chối.

## 8. Vấn đề mở cho Phong (T-02)

1. `common/preprocess.py` là bản tham chiếu, khớp từng pixel với `crop_image_from_gray` + `apply_clahe` + `A.Resize(600, 600)` (albumentations 2.0.8, OpenCV 4.13.0); cần Phong xác nhận đây đúng là pipeline của T-02.
2. Resize thẳng về 600×600 không giữ tỉ lệ khung hình: với ảnh bị cắt trên/dưới (tỉ lệ trung vị 1,24) đĩa võng mạc bị kéo giãn dọc. Nếu muốn giữ tỉ lệ (pad về hình vuông) thì phải đổi trước khi trích đặc trưng; hiện chúng tôi giữ đúng như tham chiếu.
3. CLAHE áp dụng ở độ phân giải gốc với lưới 8×8 cố định, nên kích thước ô CLAHE theo pixel khác nhau giữa các camera (474 đến 4.288 px chiều rộng).
4. Resize dùng nội suy bilinear (mặc định của `A.Resize`), không phải `INTER_AREA`; khi thu nhỏ ảnh 4.288 px có thể gây răng cưa. Giữ nguyên để khớp tham chiếu.

## 9. Vấn đề mở cho cả nhóm

1. **Số lượng split** 2.565/549/548 khác bảng (2.524/569/569). Cần nhóm chốt: chấp nhận thủ tục đã ghi rõ ở đây, hoặc người viết bảng cung cấp thủ tục gốc.
2. **Hai nhóm gần trùng khổng lồ** (282 và 182 ảnh, gần như toàn grade 0, camera 1050×1050) đều rơi vào train. Do đó tỉ lệ ảnh 1050×1050 là 29,9% ở train nhưng 16,8% ở val và 21,0% ở test (`stats/tables/resolution_distribution.csv`). Grade vẫn cân bằng; đây là khác biệt về camera giữa các split, cần nêu trong báo cáo.
3. **Rò rỉ qua EyePACS:** mô hình Stage-1 được tiền huấn luyện trên EyePACS; 400 ảnh APTOS gần trùng với ảnh EyePACS (val 27, test 38). `final_table.py` xuất thêm bảng độ nhạy bỏ các ảnh này.
4. **Nhãn mâu thuẫn:** 61 nhóm (603 ảnh) có ảnh gần trùng nhưng nhãn khác nhau; giữ nguyên nhãn gốc, mỗi nhóm nằm trọn trong một split (val có 10 nhóm/26 ảnh, test có 10 nhóm/24 ảnh).
5. **Trước gate cần:** điền tên file preds thật vào `gate/protocol.json` (hiện là `preds/svm.csv`, `preds/rf.csv`, `preds/b7_cbam.csv`; mục `extension_methods` để trống vì theo `ML2G/STATUS.md`, agent B ghi nhận người dùng đã hủy nghiên cứu CNN nhẹ; công cụ vẫn hỗ trợ nếu cần thêm dòng mở rộng), commit, chạy `check_preds --strict` và `review/check_classical.py` cho SVM và RF. Nhánh cổ điển cần lưu scaler và log lưới cấu hình theo định dạng ở mục 7.
6. Mọi nhãn chỉ được ghép lúc chạy; `splits/all_ids.csv`, `preds/`, `features/`, `cache/` không được commit.
