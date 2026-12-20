"""T-08: fine-tune B7+CBAM from the EyePACS Stage-1 checkpoint on the ML2 train split.

Original Stage-2 recipe (ProjectDR2026/src/training/train_stage2.py) under the ML2
protocol: AdamW lr 2e-5 wd 1e-5, CosineAnnealingLR(T_max=epochs, eta_min=1e-6)
stepped once per epoch, 20 epochs, batch 16 (micro-batch + gradient accumulation),
AMP fp16 + GradScaler, Smooth L1 on the regression score, Stage-2 train-only
augmentation, 1-view validation, epoch selected by val RMSE. Seed 42.
Resumable: last.pt is written after every epoch; best.pt keeps the best val RMSE.
Only train and val rows are read here; test is never touched.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402


def vn():
    return time.strftime('%F %H:%M:%S', time.gmtime(time.time() + 7 * 3600))


def log(*a):
    print(f'[{vn()} VN]', *a, flush=True)


def atomic_save(obj, path):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_for_epoch(e, base, eta_min, T):
    """Closed form of CosineAnnealingLR stepped once per epoch (as in train_stage2.py)."""
    return eta_min + (base - eta_min) * (1 + math.cos(math.pi * e / T)) / 2


def qwk_fixed(y, s):
    from sklearn.metrics import cohen_kappa_score
    p = np.digitize(s, [0.5, 1.5, 2.5, 3.5])
    return float(cohen_kappa_score(y, p, weights='quadratic'))


def gpu_procs():
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=60).stdout
        rows = [r.split(',') for r in out.strip().splitlines() if r.strip()]
        mine = [float(m) / 1024 for p, m in rows if int(p) == os.getpid()]
        return len(rows), (mine[0] if mine else float('nan'))
    except Exception:
        return -1, float('nan')


@torch.no_grad()
def evaluate(model, ids, grades, args):
    model.eval()
    ds = D.FundusDS(ids, grades, D.eval_transforms())
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=args.workers, pin_memory=False)
    out = np.zeros(len(ds), dtype=np.float32)
    for x, _, idx in dl:
        x = x.cuda(non_blocking=True)
        if args.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=args.amp):
            s = model(x).float().squeeze(1)
        out[idx.numpy()] = s.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--wd', type=float, default=1e-5)
    ap.add_argument('--eta-min', type=float, default=1e-6)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--micro', type=int, default=8)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--mem-cap-gb', type=float, default=0)
    ap.add_argument('--no-amp', dest='amp', action='store_false')
    ap.add_argument('--no-channels-last', dest='channels_last', action='store_false')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', type=int, default=0, help='SMOKE ONLY: n images, fake split')
    ap.add_argument('--max-steps', type=int, default=0, help='SMOKE ONLY: stop after n optimizer steps')
    args = ap.parse_args()
    assert args.batch % args.micro == 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    frac = M.set_mem_cap(args.mem_cap_gb)

    tab = D.smoke_table(args.smoke) if args.smoke else D.load_table()
    tr = tab[tab.split == 'train'].reset_index(drop=True)
    va = tab[tab.split == 'val'].reset_index(drop=True)
    log(f'train={len(tr)} val={len(va)} micro={args.micro} accum={args.batch // args.micro} amp={args.amp} '
        f'channels_last={args.channels_last} mem_frac={frac} torch={torch.__version__}')

    model = M.build(M.STAGE1).cuda()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)

    start, best, hist = 0, (float('inf'), -1), []
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        start, best, hist = ck['epoch'] + 1, tuple(ck['best']), ck['history']
        log(f'RESUME from epoch {start} (best val RMSE {best[0]:.4f} @ {best[1]})')
        del ck
    with open(out / 'segments.log', 'a') as f:
        f.write(f'{vn()} start_epoch={start} pid={os.getpid()}\n')

    ds_tr = D.FundusDS(tr.image_id, tr.grade, D.train_transforms())
    n = len(ds_tr)
    t_run = time.time()
    for ep in range(start, args.epochs):
        lr = lr_for_epoch(ep, args.lr, args.eta_min, args.epochs)
        for g in opt.param_groups:
            g['lr'] = lr
        perm = np.random.default_rng(args.seed * 1000 + ep).permutation(n)
        mbs, meta = [], []
        for g0 in range(0, n, args.batch):
            grp = perm[g0:g0 + args.batch]
            for j in range(0, len(grp), args.micro):
                mbs.append(grp[j:j + args.micro].tolist())
                meta.append((len(grp), j + args.micro >= len(grp)))
        dl = DataLoader(ds_tr, batch_sampler=mbs, num_workers=args.workers, worker_init_fn=D.worker_init,
                        generator=torch.Generator().manual_seed(args.seed * 1000 + ep), pin_memory=False)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); last_hb = t0
        loss_sum, seen, steps, nonfinite = 0.0, 0, 0, 0
        for k, (x, y, _) in enumerate(dl):
            gsize, is_last = meta[k]
            x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True)
            if args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=args.amp):
                s = model(x)
            loss = F.smooth_l1_loss(s.float().squeeze(1), y, reduction='sum') / gsize
            if not torch.isfinite(loss):
                nonfinite += 1
            scaler.scale(loss).backward()
            loss_sum += loss.item() * gsize; seen += len(y)
            if is_last:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                steps += 1
                if args.max_steps and steps >= args.max_steps:
                    break
            if time.time() - last_hb > 120:
                last_hb = time.time()
                r = seen / (last_hb - t0)
                log(f'ep {ep + 1}/{args.epochs} img {seen}/{n} loss {loss_sum / max(seen, 1):.4f} '
                    f'{r:.2f} img/s epoch-ETA {(n - seen) / max(r, 1e-9) / 60:.1f} min')
        t_train = time.time() - t0
        t1 = time.time()
        sv = evaluate(model, va.image_id, va.grade, args)
        t_val = time.time() - t1
        yv = va.grade.values.astype(np.float32)
        finite = bool(np.isfinite(sv).all())
        rmse = float(np.sqrt(np.mean((sv - yv) ** 2))) if finite else float('nan')
        nproc, smi_gb = gpu_procs()
        row = dict(epoch=ep + 1, lr=lr, train_loss=loss_sum / max(seen, 1), val_rmse=rmse,
                   val_mae=float(np.mean(np.abs(sv - yv))) if finite else float('nan'),
                   val_qwk_fixed_thr=qwk_fixed(va.grade.values, sv) if finite else float('nan'),
                   train_s=round(t_train, 1), val_s=round(t_val, 1), train_img_s=round(seen / t_train, 3),
                   opt_steps=steps, nonfinite_loss=nonfinite, scaler_scale=float(scaler.get_scale()) if args.amp else 1.0,
                   peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2),
                   smi_gb=round(smi_gb, 2), rss_anon_gb=round(M.rss_anon_gb(), 2), gpu_procs=nproc, end_vn=vn())
        hist.append(row)
        log('EPOCH', json.dumps(row))
        if not finite or (nonfinite > 0 and nonfinite == len(mbs)):
            log('UNSTABLE: non-finite validation scores or loss; rerun with --no-amp')
            sys.exit(3)
        if rmse < best[0]:
            best = (rmse, ep + 1)
            atomic_save(model.state_dict(), out / 'best.pt')
            (out / 'best.json').write_text(json.dumps(dict(epoch=ep + 1, val_rmse=rmse, saved_vn=vn())))
            log(f'best val RMSE {rmse:.4f} at epoch {ep + 1}')
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep,
                         best=list(best), history=hist, args=vars(args)), out / 'last.pt')
        import csv
        with open(out / 'history.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys())); w.writeheader(); w.writerows(hist)
        if args.max_steps:
            break
    (out / 'train_done.json').write_text(json.dumps(dict(
        best_epoch=best[1], best_val_rmse=best[0], epochs=len(hist), finished_vn=vn(),
        segment_wall_s=round(time.time() - t_run, 1), args=vars(args)), indent=1))
    log('TRAIN DONE', best)


if __name__ == '__main__':
    main()
