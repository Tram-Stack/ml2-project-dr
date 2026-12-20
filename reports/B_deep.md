# B — Nhánh deep: T-08 (fine-tune B7+CBAM) và T-09 (đặc trưng Stage-1)

Agent B, 2026-12-20 (giờ VN). Cả hai lượt chạy là **bản chuẩn bị cho Phong review** (T-08 và T-09 là task của Phong; Phong có thể dùng hoặc chạy lại). Không có chỉ số test nào trong tài liệu này: test bị niêm phong đến gate T-16.

## 0. Phạm vi

- Kế hoạch ban đầu (mở rộng tối 19/12) là nghiên cứu độ chính xác và chi phí của 6 CNN nhẹ hoặc cũ (ResNet-50, MobileNetV3-L, B3, B4, ConvNeXt-S, B7+CBAM khởi tạo ImageNet).
- **02:55 VN, người dùng thu hẹp phạm vi:** đề tài chỉ cần **một** mô hình deep là B7+CBAM, vì phép so sánh là deep với SVM/RF cổ điển. Nghiên cứu CNN nhẹ bị bỏ.
- Lúc đó chưa có job nào của nghiên cứu CNN nhẹ được khởi chạy (mới chỉ kiểm tra tải trọng số timm trên CPU), nên **không có gì phải huỷ**. Không có file `light/` hay `B_light.md` nào.
- Mã nhánh deep: `ML2G/deep/`.
  - `cbam_model.py` và `rounder.py` là bản sao byte-identical của `ProjectDR2026/src/training/model.py` và `rounder.py` (sha256 trùng nguồn).
  - Các file viết mới: `data.py`, `models.py`, `train.py`, `predict.py`, `val_metrics.py`, `cost.py`, `features.py`, `summarize.py`, `pipeline.sh`, `resources.env`, `smoke.sh`.

## 1. T-08 — "T-08 run prepared for Phong's review"

**Mô hình.** EfficientNet-B7 (`tf_efficientnet_b7_ns`, timm 1.0.28 → `tf_efficientnet_b7.ns_jft_in1k`) + CBAM + Linear(2560→1), dùng đúng lớp `APTOSModel` của nhóm.

**Khởi tạo.** Checkpoint Stage-1 EyePACS `stage1_best.pth`:
- sha256 `24302d2f…aebc`;
- nạp `strict=True`, khớp đủ 1203 khoá;
- không tải trọng số ImageNet (`pretrained=False`).

**Dữ liệu.**
- Split của agent A `splits/all_ids.csv` (sha256 `b07fa2e8…7248`): train 2565 / val 549 / test 548.
- Ảnh vào là `cache/pre600` do `common/preprocess.py` sinh ra: crop viền đen tol=7, CLAHE trên kênh L (clip 2.0, 8×8), resize 600×600 INTER_LINEAR. Agent A đã kiểm tra cache trùng pixel với preprocess.
- Chỉ đọc hàng train và val. Hàng test chỉ dùng để **ghi** dự đoán.

**Recipe** (giữ nguyên Stage-2 gốc `train_stage2.py`, đặt dưới protocol ML2):

| Thành phần | Giá trị |
|---|---|
| Optimizer | AdamW, lr 2e-5, weight decay 1e-5 (mọi tham số, như bản gốc) |
| Lịch lr | CosineAnnealingLR(T_max=20, eta_min=1e-6), bước theo epoch, không warmup (như bản gốc) |
| Số epoch | 20 |
| Batch | 16 = micro-batch 8 × tích luỹ gradient 2. Loss của mỗi nhóm 16 ảnh được chuẩn hoá đúng bằng mean trên nhóm; nhóm cuối có 5 ảnh |
| Độ chính xác | AMP fp16 + GradScaler. Loss Smooth L1 (beta 1) tính ở fp32. Nếu có NaN thì tự chuyển fp32; điều này sẽ được ghi lại nếu xảy ra |
| Augmentation (chỉ train) | albumentations 2.0.8, đúng `train_stage2.py`: RandomResizedCrop 600 scale (0.8, 1.0) p=1; HorizontalFlip 0.5; VerticalFlip 0.5; Rotate ±30° p=0.5; ColorJitter(0.2, 0.2, 0.2, hue 0.1) p=0.5; Normalize ImageNet |
| Val / dự đoán | 1 view, không TTA: Resize 600 (no-op) + Normalize, AMP |
| Chọn epoch | val RMSE của điểm liên tục (không phụ thuộc ngưỡng) |
| Ngưỡng | `eval.thresholds.fit_thresholds` của protocol chung: Nelder–Mead, init 0.5/1.5/2.5/3.5, tối đa QWK, **chỉ trên val**, sidecar `preds/b7_finetune.thresholds.json`. Ngưỡng của `OptimizedRounder` gốc cũng được ghi lại trong `deep/runs/t08/thresholds.json` để tham khảo |
| Seed | 42. Hoán vị mỗi epoch = `default_rng(42000 + epoch)`. Seed của worker và augmentation suy ra từ generator của DataLoader. cudnn.benchmark bật nên kết quả không bit-exact |
| DataLoader | 4 worker, không cache ảnh trong RAM |
| Định dạng bộ nhớ | channels_last (chỉ để tăng tốc, phép toán không đổi) |

**Khác biệt so với Stage-2 gốc và lý do:**

1. Split theo nhóm near-duplicate của ML2 thay cho fold 0 của `train_folds.csv`. Đây là protocol.
2. RandomResizedCrop lấy từ ảnh đã resize 600, không phải từ ảnh crop độ phân giải gốc. Lý do: mọi phương pháp dùng cùng đầu vào `common/preprocess.py`.
3. Val 1 view, không TTA (bản gốc dùng 3 view). Đây là protocol.
4. Chọn epoch theo val RMSE (bản gốc chọn theo val QWK sau khi fit ngưỡng mỗi epoch). Đây là protocol.
5. Batch 16 qua tích luỹ 2 × 8 nên BatchNorm thống kê trên 8 ảnh, không phải 16. Lý do là ngân sách GPU dùng chung: micro-batch 8 cần khoảng 16 GB, batch 16 thật cần khoảng 30 GB.
6. Ngưỡng do module `eval/` chung fit (có sort ngưỡng) để SVM/RF và B7 dùng cùng một hàm.

**Đầu ra.**
- `preds/b7_finetune.csv`: các cột image_id, split, true_grade, score, pred_grade. Gồm 549 hàng val và 548 hàng test theo thứ tự `all_ids.csv`. Test chỉ được ghi, **không chấm**.
- Kèm sidecar ngưỡng.
- `deep/runs/t08/val_metrics.json` (chỉ val) chứa:
  - kết quả `eval.check_preds --strict`;
  - QWK, accuracy, macro-F1, RMSE và ma trận nhầm lẫn;
  - CI 95% bootstrap (B=2000, seed 42) theo ảnh và theo nhóm near-duplicate.
- `deep/runs/t08/cost.json`.
- `deep/runs/t08/history.csv`: mỗi epoch một dòng.

## 2. T-09 — "T-09 prepared for Phong's review"

- **Đặc trưng.** Lấy từ B7+CBAM Stage-1 **đóng băng** (cùng checkpoint, strict): output CBAM → global average pooling → 2560 chiều. Đây chính là đầu vào của lớp Linear Stage-1. Mã tự kiểm tra trên batch đầu: `head(feature)` phải bằng `model(x)`.
- **Cách trích.** Chế độ eval, không augmentation, 1 view, 600×600 từ `cache/pre600`, chuẩn hoá ImageNet. Dùng autocast fp16 (cùng độ chính xác suy luận với nhánh deep, để so chi phí công bằng) và lưu float32.
- **Phạm vi.** Cả 3662 ảnh, theo thứ tự hàng của `all_ids.csv`.
- **Đầu ra:**
  - `features/cnn_eyepacs.npy` (3662×2560 float32);
  - `features/cnn_eyepacs_ids.csv` (row, image_id);
  - `features/cnn_eyepacs.npy.sha256`;
  - `features/cnn_eyepacs_meta.json`: sha256 của checkpoint và của all_ids, phiên bản thư viện, thời gian trích (ms/ảnh) cho T-18.
- **Chạy.** Xếp hàng lớp `light` lúc 02:37. Cả 4 light slot bị LESX-I7 giữ (các job dài, dự kiến đến khoảng 07:30), nên sau 60 phút (03:38) pipeline huỷ wrapper đang chờ của chính nó (đúng PID 2670666) và chạy qua heavy slot 2 còn trống. Mọi chuyện được ghi trong `deep/runs/t09/log`.

## 3. Chi phí và tiến độ

Máy: NVIDIA GB10 (DGX Spark, bộ nhớ hợp nhất 121 GB). GPU **dùng chung**: lúc đo có 4 tiến trình suy luận LESX và 1 Jupyter, GPU-util khoảng 96%. Vì vậy thời gian là cận trên, so với máy rảnh.

| Mục | Giá trị | Nguồn |
|---|---|---|
| Tham số | 64.61 M | `deep/runs/smoke/cost.json` |
| MACs @600×600 | 37.75 GMACs (75.49 GFLOPs; chỉ conv/matmul) | như trên |
| Bộ nhớ GPU đỉnh khi train, micro-batch 8 | 15.27 GB allocated / 16.06 GB reserved / 16.3 GB theo nvidia-smi; RSS host 2.3 GB | smoke |
| Đặt chỗ gpu_run | heavy, DR_JOB_GB=21, cap CUDA trong tiến trình 18 GB, MemoryMax host 32G | `deep/resources.env` |
| Tốc độ train đo được | khoảng 2.5 ảnh/s ở trạng thái ổn định (epoch 2: 2.497); epoch 1 trung bình 2.11 ảnh/s vì có khoảng 2 phút cudnn autotune ở các bước đầu | `deep/runs/t08/log`, `history.csv` |
| Thời gian / epoch (train + val) | epoch 1: train 1214 s + val 124 s = 22.3 phút (có autotune). Epoch 2: train 1027 s + val 62 s = **18.2 phút** (2.50 ảnh/s). Bộ nhớ đỉnh 16.35 GB reserved, dưới cap 18 GB | `history.csv` epoch 1 |
| ETA T-08 (20 epoch + predict + cost) | bắt đầu 02:37. 18 epoch còn lại × khoảng 18.2 phút, nên train xong khoảng **08:45 VN 20/12**. Predict, val metrics và cost mất thêm khoảng 10–15 phút, nên `DONE` khoảng **09:00 VN**. Có thể sớm hơn khi LESX-I7 trả GPU (dự kiến khoảng 07:30–07:45) | ngoại suy |
| Suy luận batch 1 (smoke, GPU chia sẻ) | khoảng 121 ms/ảnh chỉ forward (median), khoảng 136 ms/ảnh end-to-end từ PNG | smoke `cost.json` |
| T-09 | không có light slot trong 60 phút (cả 4 slot bị LESX-I7 giữ), nên lúc 03:38 pipeline huỷ wrapper đang chờ của chính nó (PID 2670666) và chạy qua heavy slot 2 (DR_JOB_GB=14, cap 10 GB). Chunk đầu đạt 3.47 ảnh/s, ước xong khoảng **03:57 VN** | `deep/runs/t09/log` |

Số đo chi phí cuối cùng cho T-18 sẽ có sau khi chạy xong, trong `deep/runs/t08/cost.json` (gồm thời gian train từng epoch, tổng giờ train, ms/ảnh ở batch 1 trên 200 ảnh val sau 20 ảnh warm-up, và số tiến trình GPU đồng thời lúc đo) và `features/cnn_eyepacs_meta.json`.

## 4. Kết quả VAL

**Đang chờ**: các lượt chạy chưa xong. Khi `deep/runs/t08/DONE` xuất hiện, chạy lệnh sau để sinh `reports/B_deep_results.md` từ các file JSON (chỉ val, không gõ tay số liệu):

```
cd ~/Projects/USTH/2027_DR/ML2G && ../.venv_A/bin/python deep/summarize.py
```

## 5. Vận hành

- **Pipeline** (`deep/pipeline.sh t08|t09`, chạy tách rời bằng `setsid -f nohup`):
  - T-08 chạy train (heavy) → predict (light) → val_metrics (CPU) → cost (light);
  - T-09 chạy extract (light).
- **Mỗi lượt chạy** có các file sau trong `deep/runs/<job>/`:
  - `log`, có dòng heartbeat mỗi 5 phút;
  - `STAGE`;
  - `DONE` hoặc `BLOCKED` (kèm traceback).
- **Tự thử lại** 1 lần sau khi bị kill vì bộ nhớ (rc 137/143 hoặc OOM). T-08 resume từ `last.pt` (checkpoint mỗi epoch, ghi nguyên tử); T-09 resume theo chunk 512 ảnh.
- **Tài nguyên** đọc từ `deep/resources.env` ở mỗi lần thử.
- **Smoke test** trước khi chạy thật (`deep/smoke.sh`): 32 ảnh train thật được gán nhãn giả train/val/test, 2 bước tối ưu, chạy đủ train → predict → val metrics → cost → features. Kết quả PASS lúc 02:36.
- **Không động** vào tiến trình hay file của người khác hoặc của `workers_dgx/`. Không commit, không push, không ghi danh AI.

## 6. Lưu ý và rủi ro

- Split của A là 2565/549/548, không phải 2524/569/569 như bảng kế hoạch (A đã ghi chú lý do). T-08 và T-09 dùng split của A.
- BatchNorm với micro-batch 8 khác bản gốc (16). Nếu Phong muốn giống hệt thì cần khoảng 30 GB GPU (batch 16 thật). Có thể chạy lại khi LESX giải phóng ngân sách.
- Thời gian đo trên GPU dùng chung nên không so trực tiếp được với số trên máy rảnh. Số tiến trình GPU đồng thời được ghi kèm mỗi phép đo.
