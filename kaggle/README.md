# Dataset Kaggle `ml2-dr-shared`

Kaggle giữ những gì không vào git (đặc trưng `.npy`) và giúp notebook của mọi người đọc chung một bản code + split. Ảnh APTOS không cần tải lên: thêm thẳng dữ liệu cuộc thi `aptos2019-blindness-detection` vào notebook.

## Tạo lần đầu (một người làm)

1. Nén các thư mục `common/`, `splits/`, `manifests/`, `features/`, `preds/` của repo thành một file `.zip` (giữ nguyên tên thư mục).
2. Kaggle → Datasets → New Dataset → tải file zip lên, tên `ml2-dr-shared`, để **Private**.
3. Settings → Sharing: thêm 5 thành viên còn lại làm collaborator (quyền Can edit).

Hoặc dùng Kaggle CLI: sửa `id` trong `dataset-metadata.json` thành `<username>/ml2-dr-shared`, rồi chạy từ thư mục gốc repo:

```bash
kaggle datasets create -p kaggle_upload --dir-mode zip
```

(`kaggle_upload/` là thư mục tạm chứa bản sao 5 thư mục trên và `dataset-metadata.json`.)

## Cập nhật khi có file mới

Ví dụ: Nhóm 1 xong đặc trưng CNN EyePACS (T-09), Nhóm 2 xong dự đoán của SVM và RF.

- Trên giao diện: mở dataset → New Version → thêm file vào đúng thư mục → ghi chú phiên bản (ví dụ "T-09: thêm features/cnn_eyepacs.npy").
- Hoặc từ đầu ra của một notebook: Output → Create new dataset version.
- Ghi số phiên bản mới vào cột ghi chú của việc tương ứng trong doc phân công, để mọi người biết đang dùng bản nào.

Mỗi lần code trong `common/` hoặc file trong `splits/` thay đổi trên GitHub, cũng cập nhật lên dataset một phiên bản mới.
