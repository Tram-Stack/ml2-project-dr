"""Render the T-08/T-09 numbers (VAL ONLY + cost) from result files into
reports/B_deep_results.md. Run after deep/runs/t08/DONE. Never reads test metrics
(val_metrics.json is computed on val rows only)."""
import json
from pathlib import Path

L = Path(__file__).resolve().parent
ML2G = L.parent
R = L / 'runs' / 't08'


def j(p):
    return json.loads(p.read_text()) if p.exists() else None


def ci(c, k, nd=3):
    v = c[k]
    return f"{v['point']:.{nd}f} [{v['ci_low']:.{nd}f}, {v['ci_high']:.{nd}f}]"


def main():
    vm, cost, thr, best = j(R / 'val_metrics.json'), j(R / 'cost.json'), j(R / 'thresholds.json'), j(R / 'best.json')
    feat = j(ML2G / 'features' / 'cnn_eyepacs_meta.json')
    out = ['# B_deep — kết quả (tự sinh từ file kết quả, chỉ VAL)', '',
           'Sinh bởi `deep/summarize.py` từ `deep/runs/t08/*.json` và `features/cnn_eyepacs_meta.json`. '
           'Không có chỉ số test nào (test bị niêm phong đến gate T-16).', '']
    if vm and best and thr:
        m = vm['metrics']
        out += ['## T-08 (B7+CBAM fine-tune từ Stage-1) — VAL', '',
                f"Epoch chọn theo val RMSE: **{best['epoch']}** (val RMSE {best['val_rmse']:.4f}); "
                f"ngưỡng Nelder–Mead trên val: {', '.join(f'{t:.4f}' for t in thr['thresholds'])}; n_val = {m['n']}; "
                f"CI 95% bootstrap percentile B=2000 seed 42 ({vm['engine']}).", '',
                '| Đơn vị bootstrap | QWK | Accuracy | Macro-F1 | RMSE |', '|---|---|---|---|---|']
        for unit, c in (('ảnh', vm['ci_image']), ('nhóm near-duplicate', vm['ci_group'])):
            if c:
                out.append(f"| {unit} | {ci(c, 'qwk')} | {ci(c, 'accuracy')} | {ci(c, 'macro_f1')} | {ci(c, 'rmse')} |")
        out += ['', 'Ma trận nhầm lẫn (val; hàng = nhãn thật 0–4, cột = dự đoán 0–4):', '', '```']
        out += [' '.join(f'{x:4d}' for x in row) for row in m['confusion']] + ['```', '']
    else:
        out += ['T-08 chưa xong (chưa có val_metrics.json).', '']
    if cost:
        out += ['## Chi phí (T-18)', '', '| Mục | Giá trị |', '|---|---|',
                f"| Tham số | {cost['params_m']} M |", f"| GMACs @600×600 | {cost['gmacs_600']} ({cost['gflops_600']} GFLOPs) |",
                f"| Bộ nhớ GPU đỉnh khi train (reserved / nvidia-smi) | {cost['peak_reserved_gb']} / {cost['peak_smi_gb']} GB |",
                f"| Thời gian / epoch (train + val) | {cost['epoch_wall_s_mean'] / 60:.1f} phút |",
                f"| Tổng thời gian train ({cost['train_epochs']} epoch) | {cost['train_total_h']} giờ |",
                f"| Suy luận batch 1, chỉ forward (mean / median) | {cost['infer_batch1_score']['model_forward_ms']['mean']} / {cost['infer_batch1_score']['model_forward_ms']['median']} ms/ảnh |",
                f"| Suy luận batch 1, end-to-end từ PNG 600 | {cost['infer_batch1_score']['end_to_end_ms']['mean']} ms/ảnh |",
                f"| Trích đặc trưng Stage-1 batch 1, forward | {cost['infer_batch1_feature']['model_forward_ms']['mean']} ms/ảnh |",
                f"| Tiến trình GPU đồng thời khi đo | train {cost['gpu_procs_during_training']}, suy luận {cost['gpu_procs_during_inference']} |", '']
    if feat:
        out += ['## T-09 đặc trưng', '',
                f"`features/cnn_eyepacs.npy` {feat['shape']} {feat['dtype']}, sha256 `{feat['sha256']}`; "
                f"{feat.get('ms_per_image_batch16_wall')} ms/ảnh (batch 16, wall) trong phiên trích xuất.", '']
    (ML2G / 'reports' / 'B_deep_results.md').write_text('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
