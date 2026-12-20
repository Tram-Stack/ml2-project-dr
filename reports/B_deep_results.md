# B_deep — kết quả (tự sinh từ file kết quả, chỉ VAL)

Sinh bởi `deep/summarize.py` từ `deep/runs/t08/*.json` và `features/cnn_eyepacs_meta.json`. Không có chỉ số test nào (test bị niêm phong đến gate T-16).

## T-08 (B7+CBAM fine-tune từ Stage-1) — VAL

Epoch chọn theo val RMSE: **16** (val RMSE 0.4667); ngưỡng Nelder–Mead trên val: 0.4834, 1.5605, 2.5920, 3.4392; n_val = 549; CI 95% bootstrap percentile B=2000 seed 42 (ML2G eval/ (agent A, T-07)).

| Đơn vị bootstrap | QWK | Accuracy | Macro-F1 | RMSE |
|---|---|---|---|---|
| ảnh | 0.918 [0.896, 0.937] | 0.832 [0.800, 0.863] | 0.689 [0.630, 0.741] | 0.467 [0.407, 0.527] |
| nhóm near-duplicate | 0.918 [0.892, 0.938] | 0.832 [0.792, 0.868] | 0.689 [0.630, 0.743] | 0.467 [0.402, 0.536] |

Ma trận nhầm lẫn (val; hàng = nhãn thật 0–4, cột = dự đoán 0–4):

```
 264    7    0    0    0
   4   32   18    1    0
   0   20  124    5    1
   0    0   11   13    5
   0    1   12    7   24
```

## Chi phí (T-18)

| Mục | Giá trị |
|---|---|
| Tham số | 64.61 M |
| GMACs @600×600 | 37.75 (75.49 GFLOPs) |
| Bộ nhớ GPU đỉnh khi train (reserved / nvidia-smi) | 16.62 / 16.86 GB |
| Thời gian / epoch (train + val) | 21.4 phút |
| Tổng thời gian train (20 epoch) | 7.14 giờ |
| Suy luận batch 1, chỉ forward (mean / median) | 163.37 / 158.7 ms/ảnh |
| Suy luận batch 1, end-to-end từ PNG 600 | 191.6 ms/ảnh |
| Trích đặc trưng Stage-1 batch 1, forward | 162.73 ms/ảnh |
| Tiến trình GPU đồng thời khi đo | train [5, 7, 8], suy luận [8, 8] |

## T-09 đặc trưng

`features/cnn_eyepacs.npy` [3662, 2560] float32, sha256 `a45c74395d3c6965a3bd2b4fd67b4399a9994ac1ed27e46883f18b8f07e9b05f`; 179.38 ms/ảnh (batch 16, wall) trong phiên trích xuất.
