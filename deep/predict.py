"""T-08 predictions: best-val-RMSE checkpoint -> preds/b7_finetune.csv (val + test).

1 view, no TTA, AMP as in training. Thresholds: the shared ML2G protocol
eval.thresholds (deterministic Nelder-Mead on val, init 0.5/1.5/2.5/3.5, maximise QWK, sorted),
fitted on val only, sidecar preds/<stem>.thresholds.json written as eval.thresholds does.
The group's original OptimizedRounder is fitted too, for reference only.
Test rows get a score and pred_grade but NO metric is computed on them here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402
from rounder import OptimizedRounder  # noqa: E402  (verbatim copy of ProjectDR2026 rounder.py)
from eval.thresholds import apply_thresholds, fit_from_preds, fit_thresholds, sidecar_path  # noqa: E402


@torch.no_grad()
def score(model, ids, amp=True, workers=4, channels_last=True):
    ds = D.FundusDS(ids, np.zeros(len(ids)), D.eval_transforms())
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=workers)
    out = np.zeros(len(ds), dtype=np.float32)
    for x, _, idx in dl:
        x = x.cuda(non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            out[idx.numpy()] = model(x).float().squeeze(1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='run dir with best.pt and last.pt')
    ap.add_argument('--out-csv', required=True)
    ap.add_argument('--mem-cap-gb', type=float, default=0)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    targs = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)['args']
    M.set_mem_cap(args.mem_cap_gb)

    tab = D.smoke_table(args.smoke) if args.smoke else D.load_table()
    rows = tab[tab.split.isin(['val', 'test'])].reset_index(drop=True)  # all_ids.csv order kept
    model = M.build(run / 'best.pt', check_sha=False).cuda().eval()
    if targs['channels_last']:
        model = model.to(memory_format=torch.channels_last)
    t0 = time.time()
    s = score(model, rows.image_id, amp=targs['amp'], channels_last=targs['channels_last'])
    t_pred = time.time() - t0
    assert np.isfinite(s).all()

    s = np.round(s.astype(np.float64), 6)  # the exact values written to the CSV
    val = rows.split.values == 'val'
    yv = rows.grade.values[val]
    thr = fit_thresholds(s[val], yv)
    pred = apply_thresholds(s, thr)
    rnd = OptimizedRounder()
    rnd.fit(s[val], yv)

    out = pd.DataFrame(dict(image_id=rows.image_id, split=rows.split, true_grade=rows.grade.astype(int),
                            score=s, pred_grade=pred.astype(int)))
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    if not args.smoke:
        side = fit_from_preds(args.out_csv)  # identical refit on the written val rows
        assert np.allclose(side['thresholds'], thr)
        sidecar_path(args.out_csv).write_text(json.dumps(side, indent=2) + '\n')
    best = json.loads((run / 'best.json').read_text())
    (run / 'thresholds.json').write_text(json.dumps(dict(
        thresholds=[float(x) for x in thr], init=[0.5, 1.5, 2.5, 3.5],
        method='eval.thresholds.fit_thresholds (deterministic Nelder-Mead, sorted; shared ML2G protocol)',
        original_optimizedrounder_thresholds=[float(x) for x in rnd.coef_['x']],
        fitted_on='val', n_val=int(val.sum()), best_epoch=best['epoch'], best_val_rmse=best['val_rmse'],
        n_rows=len(out), n_test_rows_written_unscored=int((~val).sum()), predict_s=round(t_pred, 1)), indent=1))
    print('wrote', args.out_csv, len(out), 'rows; thresholds', thr.round(4).tolist(), flush=True)


if __name__ == '__main__':
    main()
