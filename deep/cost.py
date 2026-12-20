"""Cost of the deep branch (for T-18): params, GMACs at 600x600, peak GPU memory,
train wall-clock per epoch and total, inference ms/image at batch 1 over 200 val
images after 20 warm-up images (fine-tuned model score, and frozen Stage-1
feature extraction for the SVM/RF branch). Same machine; the GPU is shared, so the
number of concurrent GPU processes is recorded with every timing.
"""
import argparse
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402


def n_gpu_procs():
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=60).stdout
        return len([r for r in out.splitlines() if r.strip()])
    except Exception:
        return -1


def summ(v):
    v = sorted(v)
    return dict(mean=round(st.mean(v), 2), median=round(st.median(v), 2), p90=round(v[int(0.9 * (len(v) - 1))], 2), n=len(v))


@torch.no_grad()
def time_batch1(fn, ids, amp, warm=20, n=200):
    tf = D.eval_transforms()
    gpu_ms, e2e_ms = [], []
    for k, iid in enumerate(ids[:warm + n]):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        x = tf(image=D.read_rgb600(iid))['image'].unsqueeze(0)
        x = x.cuda().contiguous(memory_format=torch.channels_last)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            y = fn(x)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        y.float().cpu()
        t3 = time.perf_counter()
        if k >= warm:
            gpu_ms.append(1000 * (t2 - t1)); e2e_ms.append(1000 * (t3 - t0))
    return dict(model_forward_ms=summ(gpu_ms), end_to_end_ms=summ(e2e_ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--mem-cap-gb', type=float, default=0)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    M.set_mem_cap(args.mem_cap_gb)
    torch.backends.cudnn.benchmark = True
    tab = D.smoke_table(args.smoke) if args.smoke else D.load_table()
    vids = tab[tab.split == 'val'].image_id.tolist()
    if args.smoke:
        vids = (vids * 30)[:220]

    model = M.build(run / 'best.pt', check_sha=False).cuda().eval().to(memory_format=torch.channels_last)
    n_par = sum(p.numel() for p in model.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, 3, 600, 600, device='cuda').contiguous(memory_format=torch.channels_last))
    flops = fc.get_total_flops()

    procs_before = n_gpu_procs()
    t_score = time_batch1(lambda x: model(x), vids, amp=True)
    t_feat = time_batch1(lambda x: M.pooled_features(model, x), vids, amp=True)  # same backbone, head dropped
    procs_after = n_gpu_procs()

    hist = pd.read_csv(run / 'history.csv')
    seg = (run / 'segments.log').read_text().strip().splitlines() if (run / 'segments.log').exists() else []
    res = dict(
        model='tf_efficientnet_b7_ns + CBAM + Linear(2560,1)', params=int(n_par), params_m=round(n_par / 1e6, 2),
        gmacs_600=round(flops / 2 / 1e9, 2), gflops_600=round(flops / 1e9, 2),
        flop_counter='torch.utils.flop_counter (conv/matmul only; FLOPs = 2 x MACs)',
        train_epochs=int(len(hist)),
        train_s_per_epoch_mean=round(float(hist.train_s.mean()), 1),
        val_s_per_epoch_mean=round(float(hist.val_s.mean()), 1),
        epoch_wall_s_mean=round(float((hist.train_s + hist.val_s).mean()), 1),
        train_total_h=round(float((hist.train_s + hist.val_s).sum()) / 3600, 2),
        train_img_s_mean=round(float(hist.train_img_s.mean()), 2),
        peak_alloc_gb=float(hist.peak_alloc_gb.max()), peak_reserved_gb=float(hist.peak_reserved_gb.max()),
        peak_smi_gb=float(hist.smi_gb.max()), rss_anon_gb_max=float(hist.rss_anon_gb.max()),
        train_segments=len(seg), gpu_procs_during_training=sorted(set(int(v) for v in hist.gpu_procs)),
        infer_batch1_score=t_score, infer_batch1_feature=t_feat,
        infer_amp='fp16 autocast', infer_images=f'{len(vids[20:220])} val images after 20 warm-up',
        gpu_procs_during_inference=[procs_before, procs_after], machine=torch.cuda.get_device_name(0),
        measured_vn=time.strftime('%F %H:%M', time.gmtime(time.time() + 7 * 3600)))
    (run / 'cost.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    main()
