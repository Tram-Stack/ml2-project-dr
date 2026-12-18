# Split train / val / test (T-03, T-04)

Bản nháp tạo bằng `make_splits.py` (seed 42). Nhóm 1 duyệt rồi chốt; Nhóm 2 rà lại ở T-17.

| Tập | Số ảnh | Độ 0 / 1 / 2 / 3 / 4 |
|---|---|---|
| train | 2,524 (68.9%) | 1,345 / 239 / 623 / 128 / 189 |
| val | 569 (15.5%) | 230 / 65 / 188 / 33 / 53 |
| test | 569 (15.5%) | 230 / 66 / 188 / 32 / 53 |
| Tổng | 3,662 | 1,805 / 370 / 999 / 193 / 295 |

## Vì sao chia như vậy

- **Ảnh gần trùng gom thành nhóm.** Nối mọi cặp trong `manifests/near_duplicate_edges.csv` và `duplicate_edges.csv` thành nhóm (thành phần liên thông). Ra 2,884 nhóm; 225 nhóm có từ 2 ảnh trở lên, gồm 1,003 ảnh. Cả nhóm luôn nằm cùng một tập.
- **Ảnh chỉ vào val/test nếu nhóm của nó đủ ba điều kiện.** 2,844 ảnh đủ điều kiện, 818 ảnh còn lại chỉ ở train:
  - không chạm ảnh train của EyePACS: 400 ảnh APTOS gần trùng EyePACS, kéo theo cả nhóm là 691 ảnh;
  - không có nhãn mâu thuẫn trong nhóm: 61 nhóm, 603 ảnh;
  - tối đa 50 ảnh: có 2 nhóm 282 và 182 ảnh, phần lớn là độ 0, do pHash nối dây chuyền nhiều ảnh bình thường trông giống nhau.
- **Phân tầng theo độ DR** trong phần đủ điều kiện, bằng StratifiedGroupKFold(5): fold 0 = test, fold 1 = val.

## Hệ quả cần ghi trong báo cáo

- Val và test có ít độ 0 hơn toàn bộ dữ liệu (40% so với 49%), vì phần lớn ảnh bị loại là độ 0. QWK và macro-F1 vẫn so được giữa các model vì mọi model dùng chung tập test.
- 61 nhóm có nhãn mâu thuẫn (cùng một mắt, khác độ) là một phát hiện về chất lượng dữ liệu, đáng đưa vào phần phân tích dữ liệu.
- Nếu muốn ít ảnh bị loại hơn, có thể nới ngưỡng ghép nhóm (ví dụ chỉ nối cặp có pHash ≤ 2): còn 131 nhóm nhiều ảnh, nhóm lớn nhất 4 ảnh. Đổi thì chạy lại script và ghi lại lý do.

## Cột của `all_ids.csv`

`image_id, split, group, group_size, touches_eyepacs, group_touches_eyepacs, conflicting_labels, eligible_eval, in_dr_pool542`

Không có cột nhãn: nhãn là dữ liệu cuộc thi Kaggle. `common.io.load_ids()` ghép cột `grade` từ `train.csv` của APTOS. `train_ids.csv`, `val_ids.csv`, `test_ids.csv` chỉ có `image_id`.

`in_dr_pool542`: ảnh thuộc pool 542 ảnh sạch của project DR (342 train, 99 val, 101 test), xem README gốc.

Thứ tự dòng của file này là thứ tự chuẩn cho mọi file `features/*.npy`.
