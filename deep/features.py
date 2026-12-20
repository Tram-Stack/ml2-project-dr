"""T-09: frozen Stage-1 B7+CBAM features for all images in all_ids.csv order.

Feature = CBAM output after global average pooling (2560-d), eval mode, no
augmentation, 600x600 pre600 cache, ImageNet normalisation, fp16 autocast
(same inference precision as the deep branch), stored as float32.
Outputs: features/cnn_eyepacs.npy, cnn_eyepacs_ids.csv, cnn_eyepacs.npy.sha256,
cnn_eyepacs_meta.json. Resumable via chunk files in features/.t09_parts/.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402


def vn():
    return time.strftime('%F %H:%M:%S', time.gmtime(time.time() + 7 * 3600))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=512)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--mem-cap-gb', type=float, default=0)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    parts = out / '.t09_parts'; parts.mkdir(exist_ok=True)
    M.set_mem_cap(args.mem_cap_gb)
    torch.backends.cudnn.benchmark = True

    tab = D.smoke_table(args.smoke) if args.smoke else D.load_table()
    ids = tab.image_id.tolist()
    model = M.build(M.STAGE1).cuda().eval().to(memory_format=torch.channels_last)
    ds = D.FundusDS(ids, np.zeros(len(ids)), D.eval_transforms())
    checked = False
    t_all = time.time(); t_gpu = 0.0; n_done_now = 0
    for c0 in range(0, len(ids), args.chunk):
        pf = parts / f'{c0:05d}.npy'
        if pf.exists():
            continue
        sub = list(range(c0, min(c0 + args.chunk, len(ids))))
        dl = DataLoader(Subset(ds, sub), batch_size=args.batch, shuffle=False, num_workers=args.workers)
        feats = []
        with torch.no_grad():
            for x, _, _ in dl:
                x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
                torch.cuda.synchronize(); t = time.time()
                with torch.autocast('cuda', dtype=torch.float16):
                    f = M.pooled_features(model, x)
                    if not checked:  # the stored feature must be exactly what the Stage-1 head sees
                        ref = model(x).float().squeeze(1)
                        via = model.head(f).float().squeeze(1)
                        assert torch.allclose(ref, via, atol=1e-2), (ref, via)
                        checked = True
                f = f.float().cpu().numpy()
                torch.cuda.synchronize(); t_gpu += time.time() - t
                feats.append(f)
        arr = np.concatenate(feats)
        assert arr.shape == (len(sub), 2560) and np.isfinite(arr).all()
        np.save(str(pf) + '.tmp.npy', arr); Path(str(pf) + '.tmp.npy').rename(pf)
        n_done_now += len(sub)
        print(f'[{vn()} VN] chunk {c0}: {len(sub)} images, {n_done_now / (time.time() - t_all):.2f} img/s', flush=True)
    t_wall = time.time() - t_all

    X = np.concatenate([np.load(parts / f'{c0:05d}.npy') for c0 in range(0, len(ids), args.chunk)]).astype(np.float32)
    assert X.shape == (len(ids), 2560)
    npy = out / 'cnn_eyepacs.npy'
    np.save(npy, X)
    pd.DataFrame(dict(row=np.arange(len(ids)), image_id=ids)).to_csv(out / 'cnn_eyepacs_ids.csv', index=False)
    h = hashlib.sha256(npy.read_bytes()).hexdigest()
    (out / 'cnn_eyepacs.npy.sha256').write_text(f'{h}  cnn_eyepacs.npy\n')
    ids_csv = D.ML2G / 'splits' / 'all_ids.csv'
    ids_csv = ids_csv if ids_csv.exists() and not args.smoke else None
    meta = dict(
        label='T-09 prepared for Phong\'s review', shape=list(X.shape), dtype='float32', sha256=h,
        row_order='splits/all_ids.csv', all_ids_sha256=M.sha256(ids_csv) if ids_csv else None,
        checkpoint=str(M.STAGE1.name), checkpoint_sha256=M.STAGE1_SHA256, model=M.TIMM_NAME + ' + CBAM (APTOSModel)',
        feature='CBAM output -> adaptive_avg_pool2d(1) -> 2560-d (input to the Stage-1 Linear head)',
        mode='eval, no augmentation, 1 view, fp16 autocast, stored float32', input='600x600 cache/pre600 (common/preprocess.py), ImageNet mean/std',
        timm=timm.__version__, torch=torch.__version__, batch=args.batch,
        n_extracted_this_session=n_done_now, wall_s_this_session=round(t_wall, 1),
        gpu_forward_s_this_session=round(t_gpu, 1),
        ms_per_image_batch16_gpu=round(1000 * t_gpu / max(n_done_now, 1), 2) if n_done_now else None,
        ms_per_image_batch16_wall=round(1000 * t_wall / max(n_done_now, 1), 2) if n_done_now else None,
        finished_vn=vn(), smoke=bool(args.smoke))
    (out / 'cnn_eyepacs_meta.json').write_text(json.dumps(meta, indent=1))
    if not args.smoke:
        shutil.rmtree(parts)
    print('T09 DONE', X.shape, h, flush=True)


if __name__ == '__main__':
    main()
