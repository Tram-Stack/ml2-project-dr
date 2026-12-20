# Báo cáo kiểm tra chéo độc lập (agent C, ML2G-REVIEW)

Người kiểm tra: agent C (chỉ đọc code/kết quả của A và B; code riêng nằm trong `review/C/`).
Thời điểm: 20/12/2026, 02:20–03:55 (giờ Việt Nam). Phạm vi: split (T-03/T-04), tiền xử lý + cache,
khung đánh giá và khóa test (T-07/T-16/T-17), nhánh deep của B (T-08 fine-tune B7+CBAM, T-09 đặc trưng
Stage-1) theo phạm vi mới của người dùng (không còn nghiên cứu 6 CNN nhẹ).
Không có số liệu test nào được tính hay xem: mọi kiểm tra đánh giá chạy trên dữ liệu tổng hợp
hoặc trên phân bố nhãn của val; gate chưa mở (`gate/OPENED.json` không tồn tại).

## 1. Kết luận nhanh

| Khu vực | Kết luận |
|---|---|
| Split (A) | **PASS**. Không rò rỉ nhóm gần trùng, tất định, nhãn/cờ đúng. Kích thước 2.565/549/548 **không khớp** con số trên bảng 2.524/569/569 (cần nhóm chốt split chuẩn). |
| Tiền xử lý + cache (A) | **PASS**. 30/30 ảnh giống từng pixel với pipeline tham chiếu; cache 30/30 giống bản chạy mới. |
| Đánh giá + khóa test (A) | **PASS** về độ đúng; khóa test chặn mọi lối vào trước gate. 1 điểm yếu nhỏ sau gate (receipt giả mạo được). |
| Nhánh deep (B) | **PASS** về rò rỉ (train chỉ dùng train, chọn epoch theo RMSE val, ngưỡng chỉ fit trên val, test chỉ ghi không chấm); T-09 tính lại độc lập khớp. M1 (bộ fit ngưỡng khác của A) **đã được B sửa** lúc ~03:44 và tôi đã kiểm tra lại; còn **M2** (tên file preds khác `gate/protocol.json`, phía A sửa). T-08 chưa xong (ETA ~09:00) nên bước predict/val metrics/cost chưa kiểm được trên kết quả thật. |
| Blocker | **Không có**. Không phát hiện rò rỉ test trong job GPU đang chạy. |

## 2. Bảng kiểm tra

Ký hiệu: PASS = đạt; FAIL = không đạt; NOTE = cần ghi chú/cân nhắc. Mã lệnh chạy trong thư mục `ML2G/`
với `.venv_A` (không có đường dẫn máy chủ trong báo cáo này).

### 2.1 Split (`splits/all_ids.csv`, sha256 `b07fa2e8…9c7248`)

| # | Kiểm tra | KQ | Bằng chứng |
|---|---|---|---|
| S1 | Cột, số dòng, id, nhãn | PASS | 5 cột đúng quy ước; 3.662 dòng, id duy nhất, trùng khớp tập id của `train.csv`; 0 nhãn lệch (`review/C/split_audit.py`) |
| S2 | Nhóm gần trùng tính lại độc lập | PASS | union-find riêng trên 3.224 cạnh của `duplicate_edges.csv` → 2.884 thành phần; phân hoạch trùng `groups.csv` và trùng cột `group` của split |
| S3 | Không nhóm nào nằm ở 2 split | PASS | 0 thành phần vượt split; 0/3.224 cạnh trùng lặp nối hai split khác nhau |
| S4 | Kích thước 70/15/15 | PASS | train 2.565 (70,04%) / val 549 (14,99%) / test 548 (14,96%); 1.976 / 452 / 456 nhóm |
| S5 | So với bảng công việc 2.524/569/569 | NOTE | **Không tái tạo**: chênh +41/−20/−21. Tôi thử thêm GroupShuffleSplit 2 bước, train_test_split theo nhóm, StratifiedGroupKFold k=7/20 (seed 42): không cách nào ra 2.524/569/569 (vd. 2.666/517/479; 2.714/474/474). Xem vấn đề M3 |
| S6 | Phân bố grade theo split | PASS | train 1264/260/699/135/207; val 271/55/150/29/44; test 270/55/150/29/44; lệch tối đa 0,09 điểm % so với toàn bộ |
| S7 | `touches_eyepacs` | PASS | 400 ảnh = đúng 400 `aptos_id` duy nhất trong `aptos_eyepacs_edges.csv`; 0 lệch; train 335 / val 27 / test 38 |
| S8 | Nhóm nhãn mâu thuẫn | PASS + NOTE | 61 nhóm / 603 ảnh, trùng cờ `conflicting_labels` của `aptos5.csv`; mỗi nhóm nằm trọn một split (train 41 nhóm/553 ảnh, val 10/26, test 10/24); mỗi ảnh giữ nhãn gốc của `train.csv` → nhất quán. Hai thành phần khổng lồ (282 và 182 ảnh, có nhãn mâu thuẫn) đều ở train |
| S9 | Tất định | PASS | Chạy lại `python -m splits.make_split` 2 lần trong 2 bản sao cách ly (PYTHONHASHSEED khác nhau): `all_ids.csv` = `b07fa2e8…`, `split_ids.csv` = `4ee2cbe9…`, giống hệt file của A |
| S10 | Pool 542 ảnh của dự án DR | NOTE | Với split mới: 381 train / 74 val / 87 test (bảng/CONTEXT ghi 342/99/101). Xem M3 |
| S11 | Độ phủ của `touches_eyepacs` | NOTE | Pool EyePACS đã quét (`eyepacs_mix.csv`) = 31.510/35.126 ảnh train EyePACS. Dựng lại split Stage-1 như `train_stage1.py` (train_test_split 0,1, stratify, seed 42) → 31.613 ảnh huấn luyện Stage-1, trong đó **3.262 ảnh chưa được quét**. Vậy cờ là cận dưới. Xem m4 |
| S12 | Nhóm nhiều ảnh trong val/test | NOTE | val: 51 nhóm nhiều ảnh (148 ảnh, lớn nhất 35); test: 58 nhóm (150 ảnh, lớn nhất 10). CI bootstrap theo ảnh hơi hẹp → nên báo thêm CI theo nhóm (A đã có `--by-group`, `final_table` có QWK CI theo nhóm) |

### 2.2 Tiền xử lý và cache

| # | Kiểm tra | KQ | Bằng chứng |
|---|---|---|---|
| P1 | `common/preprocess.py` so với tham chiếu (`preprocessing.py` + `A.Resize(600,600)`) | PASS | 30 ảnh ngẫu nhiên (seed 12345, khác mẫu 20 ảnh của A): **30/30 giống từng pixel**, max abs diff = 0. Độ nhạy của phép thử: nếu resize bằng INTER_AREA thì lệch tới 39 mức xám → phép thử phân biệt được (`review/C/prep_audit.py`) |
| P2 | Cache `pre600` so với chạy mới | PASS | 3.662 PNG + `MANIFEST.csv` 3.662 dòng; 30/30 ảnh cache giống hệt bản chạy mới và giống tham chiếu |
| P3 | Augmentation trên ảnh cache | NOTE | B áp `RandomResizedCrop` lên ảnh 600×600 đã resize, còn `train_stage2.py` gốc áp lên ảnh crop độ phân giải gốc → nội suy 2 lần. Lệch nhỏ so với công thức gốc, nhưng đúng giao thức "cùng input"; nên ghi 1 câu trong báo cáo (m5) |

### 2.3 Đánh giá (`eval/`) và khóa test

| # | Kiểm tra | KQ | Bằng chứng |
|---|---|---|---|
| E1 | QWK / accuracy / macro-F1 / confusion so với sklearn và bản tự viết | PASS | 3.000 bộ dữ liệu ngẫu nhiên (1/3 cố ý thiếu lớp): QWK lệch tối đa 3,3e-16 so với `cohen_kappa_score(weights="quadratic", labels=0..4)`, 0 so với bản riêng; accuracy, macro-F1 (mặc định sklearn), confusion: lệch 0. Trường hợp biên: hoàn hảo = 1, đoán hằng = 0, đảo ngược = −1, grade ngoài 0..4 bị từ chối (`review/C/eval_audit.py`) |
| E2 | Nhãn cố định 0..4 cho QWK | PASS + NOTE | sklearn **không** truyền `labels` cho kết quả khác trong 307/3.000 trường hợp thiếu lớp; A đúng (cố định 0..4). `deep/rounder.py` và `deep/val_metrics.py` của B dùng sklearn không có `labels` (trên val đủ 5 lớp nên không ảnh hưởng thực tế) |
| E3 | Bootstrap CI | PASS | CI QWK của A = CI của bản riêng (cùng dòng RNG seed 42, B = 2.000): [0,8913; 0,9237], lệch 0; macro-F1 lệch 0; độ phủ CI 95% trên quần thể i.i.d. tổng hợp: 93/100 |
| E4 | Bootstrap ghép cặp | PASS | diff 0,0660, CI [0,0412; 0,0944] trùng hệt bản riêng; hai phương pháp giống nhau → diff 0, p = 1 |
| E5 | Ngưỡng Nelder–Mead: đơn điệu, chỉ fit trên val | PASS | 0/40 bộ val tổng hợp cho ngưỡng không đơn điệu (hàm mục tiêu sắp xếp ngưỡng); đổi toàn bộ dòng test (score = 100, grade = 0) → ngưỡng không đổi |
| E6 | Khóa test (không có `gate/OPENED.json`) | PASS | `evaluate_preds`, `bootstrap_preds`, `paired_preds`, `load_split(DataFrame)` với split test và CLI `eval.metrics --split test`, `eval.bootstrap --split test`, `eval.final_table` đều ném `SealedTestError` (rc = 1). Thử trên file preds **tổng hợp**, không đụng nhãn test thật |
| E7 | Độ bền của gate sau khi mở | NOTE | Receipt giả chỉ cần 3 khóa với giá trị tùy ý (thử trong thư mục riêng qua `ML2G_GATE_DIR`) là `gate_opened()` = True; khi đó `load_split(<DataFrame>, "test")` chấm được mà **không** kiểm tra hash. Không ảnh hưởng trước gate. Xem m1 |
| E8 | Unit test của A | PASS | `pytest -q tests`: 122 passed |
| E9 | `check_preds` | PASS | kiểm tra cột, thứ tự `all_ids`, nhãn, score hữu hạn, `pred_grade` = cắt theo ngưỡng, ngưỡng = refit trên val (strict) |

### 2.4 Nhánh deep của B (T-08, T-09)

| # | Kiểm tra | KQ | Bằng chứng |
|---|---|---|---|
| D1 | Nạp Stage-1 strict | PASS | `deep/models.py` assert sha256 `24302d2f…aebc` rồi `load_state_dict(strict=True)`. Kiểm tra độc lập bằng `model.py` gốc của nhóm: 1.203 khóa "All keys matched", `num_features` = 2560 (`review/C/feat_check.py`) |
| D2 | Chỉ train mới vào huấn luyện; augmentation chỉ cho train | PASS | `train.py`: `tr = split == 'train'` (2.565), val 549 qua `eval_transforms` (resize no-op + normalize), không đọc test. Smoke test dùng 32 ảnh **train** gán nhãn split giả |
| D3 | Chọn epoch theo RMSE val | PASS | `best.pt` lưu khi `val_rmse` giảm; QWK@ngưỡng cố định chỉ để log (val) |
| D4 | Ngưỡng chỉ fit trên val | PASS | `predict.py`: `rnd.fit(s[val], y[val])`, áp cho val+test |
| D5 | Bộ fit ngưỡng giống các phương pháp khác | FAIL → **ĐÃ SỬA** | Bản đầu: B dùng `OptimizedRounder` (bản sao ProjectDR2026), A/SVM/RF dùng `eval/thresholds.py`. Trên 40 bộ val tổng hợp (phân bố 271/55/150/29/44): 39/40 trùng, **1/40 khác** (ngưỡng lệch tới 0,41; QWK val 0,904 so với 0,9095; 26 dòng cắt khác). B cũng không ghi sidecar `preds/b7_finetune.thresholds.json` → `check_preds --strict` ở gate sẽ so với refit của A. **B đã sửa `predict.py` (~03:44, trước bước predict của T-08)**: dùng `eval.thresholds.fit_thresholds/apply_thresholds` trên score đã làm tròn 6 chữ số, ghi sidecar `preds/b7_finetune.thresholds.json`, OptimizedRounder chỉ ghi tham khảo. Tôi chạy thử đúng đường import + khối ngưỡng của bản mới với score tổng hợp trong thư mục tạm: sidecar = ngưỡng, `check_preds --strict` = ok. Xem M1 |
| D6 | Tên file preds khớp gate | **FAIL (MAJOR)** | `gate/protocol.json` khai `"b7_cbam": "preds/b7_cbam.csv"`, pipeline của B ghi `preds/b7_finetune.csv` → `open_gate` preflight sẽ báo "preds file missing". Xem M2 |
| D7 | Test chỉ ghi, không chấm/in | PASS | grep `deep/*.py`: test chỉ xuất hiện ở `predict.py` (ghi score/pred_grade) và `val_metrics.py` (bỏ dòng test trước khi tính, `del df`); log smoke/T-08 không có metric test (grep "test" trong `deep/runs/{smoke.log,t08/log,t09/log,pipeline_*.out}` và các JSON smoke: chỉ có `n_test_rows_written_unscored`) |
| D8 | T-09: đặc trưng đúng chỗ, eval mode, không augmentation, đúng thứ tự | PASS | `features.py`: `model.eval()`, `eval_transforms`, thứ tự `load_ids()` = `all_ids.csv`, checkpoint Stage-1 có kiểm sha, nhãn không dùng (zeros). Tính lại độc lập trên CPU fp32 từ ảnh gốc qua pipeline tham chiếu (4 dòng smoke): cosine ≥ 0,999995, max abs ≤ 0,010 (fp16 vs fp32); so với đặc trưng **trước** CBAM cosine chỉ 0,32–0,80 → xác nhận lấy **sau** CBAM như `APTOSModel.forward`. File cuối `features/cnn_eyepacs.npy`: 3662×2560 float32, hữu hạn, sha256 `a45c7439…b05f` khớp file `.sha256`; `cnn_eyepacs_ids.csv` trùng thứ tự `all_ids.csv` 3662/3662; meta ghi all_ids sha `b07fa2e8…` và checkpoint sha `24302d2f…`. Tính lại độc lập 8 dòng ngẫu nhiên (train và test, không dùng nhãn): cosine 0,99993–1,0, max abs ≤ 0,0056; trước-CBAM chỉ 0,34–0,87. Kiểm tra thêm: 122 bộ đặc trưng trùng hệt (ảnh trùng pixel) đều nằm trong **một nhóm và một split** (0 vượt split) |
| D9 | Khả năng resume | PASS (đọc code) | `last.pt` mỗi epoch (model/opt/scaler/epoch/best/history), LR dạng đóng, thứ tự dữ liệu seed theo epoch; T-09 lưu từng chunk 512 ảnh. Không thử kill job thật |
| D10 | `gpu_run.sh` + cap | PASS | `ml2g-b7-t08` heavy, `DR_JOB_GB=21`, cap trong 18 GB (`mem_frac` 0,148), host cap 32G; smoke đo peak reserved 16,06 GB. `ml2g-t09` light, 14 GB / cap 10 GB |
| D11 | Batch / BatchNorm so với Stage-2 gốc | PASS + NOTE | Gốc: `batch_size=16`, `shuffle=True`, 1 forward/bước. B: micro-batch 8 × tích lũy 2; loss mỗi micro = tổng/kích thước nhóm 16 → gradient đúng bằng trung bình 16 ảnh (161 bước/epoch, nhóm cuối 5 ảnh như gốc với drop_last=False). Khác biệt duy nhất là BatchNorm: B7 có 163 lớp `BatchNorm2d` (momentum 0,1, eps 1e-3, ở chế độ train như gốc) → (a) chuẩn hoá lúc train dùng thống kê 8 ảnh thay vì 16 (nhiễu hơn, gần như thêm regularization); (b) running mean/var được cập nhật 321 lần/epoch thay vì 161, cửa sổ EMA hiệu dụng ~80 ảnh thay vì ~160 → thống kê dùng lúc eval nhiễu hơn một chút. Chọn epoch theo RMSE val ở chế độ eval nên ảnh hưởng đã nằm trong số val. B đã ghi đây là khác biệt #5 trong `B_deep.md`. Chạy lại batch 16 thật tốn ~6 GPU-giờ, ~30 GB; hiệu ứng dự kiến nhỏ hơn độ rộng CI val → **không khuyến nghị chạy lại**, chỉ cần ghi trong báo cáo (m6) |
| D12 | Đo chi phí | NOTE | `cost.py`: batch 1, 20 ảnh warm-up, 200 ảnh val, tách forward GPU và end-to-end (đọc PNG cache + normalize; **không** gồm crop/CLAHE/resize từ ảnh gốc). GPU dùng chung (5–6 tiến trình CUDA lúc đo smoke). `cnn_eyepacs_meta.json` ghi ms/ảnh ở batch 16 – không so trực tiếp với số batch 1 (m7) |
| D13 | Job còn sống, tiến triển | PASS | T-08 (`ml2g-b7-t08`, heavy slot 1) sống, epoch 3/20 xong lúc 03:36; val RMSE 0,551 → 0,535 → 0,512 (best.pt cập nhật mỗi lần); ~18 phút/epoch, 2,5 ảnh/s; lr epoch 3 = 1,9535e-5 đúng công thức cosine theo epoch của bản gốc; ETA train ~08:45–09:15, DONE ~09:00–09:30. T-09 chuyển sang heavy slot 2 lúc 03:38, xong 03:49 (rc 0). `GPU_queue.log` còn dòng "queued light ml2g-t09" không có "end" do wrapper chờ bị huỷ (chỉ là thẩm mỹ) |

## 3. Danh sách vấn đề và cách sửa

Không có **blocker** (không có gì đe dọa tập test đã khóa hay làm sai kết quả).

### MAJOR

**M1 – Hai bộ fit ngưỡng khác nhau trong cùng giao thức (B, `deep/predict.py`) — ĐÃ SỬA (~03:44), đã kiểm lại.**
Giao thức yêu cầu một thủ tục Nelder–Mead duy nhất trên val cho mọi phương pháp. `predict.py` dùng
`OptimizedRounder` (mục tiêu không sắp xếp ngưỡng, QWK sklearn không `labels`), A dùng
`eval.thresholds.fit_thresholds` (sắp xếp ngưỡng, QWK nhãn cố định, không tệ hơn điểm khởi tạo).
Thử nghiệm cho thấy 1/40 bộ val cho ngưỡng khác (QWK val thấp hơn 0,005) và khi đó `check_preds --strict`
trong preflight của gate sẽ FAIL.
Sửa (an toàn khi T-08 đang chạy vì `predict.py` chỉ được nạp ở bước sau; **không sửa `pipeline.sh` tại chỗ khi nó đang chạy**):
trong `deep/predict.py` thay khối `OptimizedRounder` bằng
```python
sys.path.insert(0, str(HERE.parent))
from eval.thresholds import fit_thresholds, apply_thresholds, sidecar_path
s = np.round(s.astype(float), 6)                      # đúng giá trị sẽ ghi vào CSV
thr = fit_thresholds(s[val], rows.grade.values[val])
pred = apply_thresholds(s, thr)
```
rồi ghi sidecar đúng định dạng A (`eval.thresholds.fit_from_preds` / `sidecar_path(out_csv)`), giữ
`runs/t08/thresholds.json` chỉ làm bản sao. Cách khác (không sửa code B): sau khi pipeline DONE chạy
`python -m eval.thresholds preds/b7_finetune.csv --write --apply` rồi `python -m eval.check_preds --strict preds/b7_finetune.csv`,
và ghi rõ trong `runs/t08/thresholds.json` là đã bị thay thế.

**M2 – Tên file preds của B7 không khớp `gate/protocol.json` (A và B).**
`protocol.json`: `"b7_cbam": "preds/b7_cbam.csv"`; B ghi `preds/b7_finetune.csv` (theo chỉ đạo của điều phối).
Sửa: A đổi dòng trong `gate/protocol.json` thành `"b7_finetune": "preds/b7_finetune.csv"` và cập nhật
`paired_comparisons` / `extension_reference` (`b7_cbam` → `b7_finetune`) trước khi commit giao thức; chạy lại
`python -m tools.rehearse_gate`.

**M3 – Split chuẩn chưa được nhóm chốt (A + cả nhóm).**
Split của A (2.565/549/548, tất định, đúng mọi kiểm tra) khác số trên bảng (2.524/569/569) và làm pool 542
ảnh DR chia thành 381/74/87 thay vì 342/99/101 như CONTEXT. Nếu có thành viên khác (vd. Phong ở T-08/T-09
trên máy khác) đã dùng split cũ thì các phương pháp sẽ ở trên **tập test khác nhau**.
Sửa: chốt `splits/split_ids.csv` sha256 `4ee2cbe9…7270` (all_ids `b07fa2e8…`) là split duy nhất, ghi hash
lên bảng công việc; cập nhật CONTEXT/ranh giới dự án DR thành 381/74/87; nếu file split gốc 2.524/569/569
tồn tại ở đâu đó thì phải đối chiếu trước khi ai đó dùng val.

### MINOR / NOTE

- **m1 (A, `eval/gate.py`, `eval/metrics.py`)**: `read_receipt()` chỉ kiểm tra có 3 khóa; nên kiểm tra
  `protocol_sha256 == protocol_hash(load_protocol())[0]` và `preds_sha256` khác rỗng; trong `load_split`,
  với `split == "test"` từ chối DataFrame (bắt buộc đường dẫn file để luôn qua `assert_preds_locked`).
- **m2 (B, `deep/val_metrics.py`) — ĐÃ SỬA**: bản đầu tìm `eval.evaluate` không tồn tại nên rơi về sklearn (smoke ghi `engine: sklearn`). Bản hiện tại dùng `check_preds --strict`, `evaluate_preds(…, "val")`, `bootstrap_preds` theo ảnh và theo nhóm. Hệ quả còn lại: `deep/smoke.sh` gọi `val_metrics.py` không có `--no-check` nên smoke sẽ FAIL ở bước check (split giả) – thêm `--no-check` vào dòng đó trong `smoke.sh` nếu muốn chạy lại smoke.
- **m3 (B, `deep/models.py`, `pipeline.sh`, `smoke.sh`)**: có đường dẫn máy chủ dạng `$HOME/Projects/...`;
  trước khi commit `deep/`, đưa đường dẫn checkpoint vào `local_paths.json` (khóa `stage1_checkpoint`, đọc bằng `common.io.get_path`).
- **m4 (A, báo cáo)**: `touches_eyepacs` là cận dưới (3.262 ảnh huấn luyện Stage-1 chưa quét). Ghi rõ trong
  báo cáo; bảng `sensitivity_no_eyepacs.csv` của `final_table.py` là đúng hướng.
- **m5 (B, báo cáo)**: ghi chú augmentation áp trên ảnh 600×600 đã cache (P3).
- **m6 (B, báo cáo)**: ghi chú micro-batch 8 × 2 (BatchNorm trên 8 ảnh).
- **m7 (B, T-18 chi phí)**: báo cáo thống nhất một cách đo cho mọi phương pháp: batch 1, cùng 200 ảnh val,
  cùng warm-up; nói rõ thời gian tiền xử lý từ ảnh gốc bị loại trừ (hoặc đo riêng một lần và cộng cho mọi phương pháp);
  ghi số tiến trình GPU đồng thời; không trộn số batch 16 của T-09 vào bảng chi phí.
- **m8 (B, `features.py`)**: các chunk `.t09_parts` không ghi hash `all_ids.csv`; nếu split đổi giữa hai lần chạy, chunk cũ bị trộn. Nên ghi hash vào thư mục parts và assert khi resume.
- **m10 (B)**: AMP + `cudnn.benchmark` → huấn luyện không tái lập bit-exact (B đã ghi). Mọi số phải lấy từ `preds/b7_finetune.csv` + sidecar đã khoá ở gate, không chạy lại rồi thay file.
- **m11 (A, ghi chú)**: đặc trưng Stage-1 (cả cosine chuẩn hoá) **không** phân biệt được ảnh gần trùng (cặp ngẫu nhiên khác nhóm p99 = 0,94), nên không dùng được để dò trùng lặp bổ sung; một số nhóm hash chứa ảnh khá khác nhau (cặp cùng nhóm p10 = 0,02) – chỉ làm split bảo thủ hơn, không gây rò rỉ.
- **m9 (B, `predict.py`/quy ước nhóm)**: `preds/*.csv` có `true_grade` của test theo quy ước bảng; mọi người
  chỉ được đọc qua `eval.*` (đã khóa). Không mở file bằng tay/pandas để xem dòng test.

## 4. Cần kiểm tra khi T-08 xong (~09:00 VN)

1. `python -m eval.check_preds --strict preds/b7_finetune.csv` = PASS, `thresholds_source = sidecar`, ngưỡng tăng dần.
2. `deep/runs/t08/val_metrics.json` có `engine = ML2G eval/` và `check_preds.ok = true`; chỉ có split val.
3. `best.json` = epoch có `val_rmse` nhỏ nhất trong `history.csv`.
4. grep log/JSON: không có metric test; `gate/OPENED.json` vẫn không tồn tại.
5. `cost.json`: `gpu_procs_during_*` được ghi; bảng T-18 dùng cùng cách đo cho SVM/RF.
6. M2 đã sửa trong `gate/protocol.json` trước khi commit giao thức; `python -m gate.open_gate --dry-run` chỉ được chạy khi đủ 3 file preds.

## 5. Tái lập

Các script của C (chỉ đọc dữ liệu, ghi trong `review/C/`): `split_audit.py`, `prep_audit.py`, `eval_audit.py`,
`feat_check.py`, `rounder_check.py`, `metrics_ref.py`. Các file đầu ra chứa id/nhãn bị `review/C/.gitignore` loại khỏi git.
```
python -B review/C/split_audit.py splits/all_ids.csv review/C/split_audit_out.json
python -B review/C/prep_audit.py 30
python -B review/C/eval_audit.py
CUDA_VISIBLE_DEVICES= python -B review/C/feat_check.py features/cnn_eyepacs.npy splits/all_ids.csv 8
```
