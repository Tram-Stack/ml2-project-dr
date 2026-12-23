# Phong — chạy benchmark chi phí trên DGX

## Nội dung gói

Mã nằm trong repo: classical/run.py (khung chạy chung), tools/measure_classical_cost.py, tools/run_classical_cost_dgx.sh. Chỉ cần git pull trên DGX. Dùng repo với các module common/, deep/, eval/ và resources.env của nhóm; không cần tải lại checkpoint từ Kaggle.

## Chuẩn bị

- Dataset riêng Version 5, thư mục ml2-dr-shared đã giải nén: features/cnn_eyepacs.npy, cnn_eyepacs_ids.csv, cnn_eyepacs_meta.json; results/rf_grid.csv và svm_grid.csv.
- Môi trường DGX chung .venv_A, scheduler workers_dgx/gpu_run.sh, GPU NVIDIA GB10.
- Thiết lập các đường dẫn common.io theo cấu hình DGX của nhóm (APTOS train.csv, pre600 cache, Stage-1 checkpoint). B7 fine-tune cần thư mục T-08 với best.pt. Scheduler lấy giới hạn từ deep/resources.env. Nếu ML2G_DGX_ROOT khác mặc định, đặt biến này theo cấu hình của server.

## Chạy

Từ thư mục repo, điền ba đường dẫn thực tế:

    bash tools/run_classical_cost_dgx.sh /path/to/version5/ml2-dr-shared /path/to/deep/runs/t08 /path/to/private/results/classical_cost_dgx.json

Đầu ra phải nằm ở thư mục riêng tư, ngoài các tệp sẽ commit. Launcher từ chối ghi đè output đã có.

Phép đo: cùng 220 ID đầu validation, 20 warm-up, 200 lượt đo, batch 1, pre600, fp16 autocast. RF và SVM chọn cấu hình đã lưu từ validation, fit lại trên train; thời gian dự đoán bao gồm trích đặc trưng CNN, StandardScaler và regressor. B7 đo bằng deep/cost.py. Script chỉ fit train và đo latency validation, không chấm test. Thời gian T09 trích đặc trưng batch 16 đã ghi riêng; không cộng lần nữa vào latency đã bao gồm CNN.

## Bàn giao sau khi chạy

Gửi classical_cost_dgx.json và log màn hình nếu có cảnh báo cho Đạt qua lưu trữ riêng của nhóm, cùng ghi chú máy/GPU và các job GPU đồng thời. Cần có ba mục results.rf, results.svm, results.b7; các tóm tắt latency phải có n=200. Đạt sẽ điền bảng chi phí và chuyển bằng chứng cho reviewer T-13. Không mở gate để đo chi phí.

## Trạng thái

Đã kiểm tra cú pháp Python ở local. Chưa chạy benchmark thật trên GPU DGX do Đạt chưa có SSH. Gói này chỉ gồm mã và hướng dẫn, không có dataset, checkpoint, nhãn, dự đoán hay ZIP kết quả.
