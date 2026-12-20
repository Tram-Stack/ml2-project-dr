"""VAL-ONLY metrics for a preds CSV via the shared ML2G eval/ module (T-07):
check_preds (format, order, thresholds), point metrics + confusion matrix, and 95%
percentile bootstrap CIs (B=2000, seed 42) at image level and near-duplicate-group level.
eval.metrics.load_split refuses test rows while the gate is closed.
"""
import argparse
import json
import sys
from pathlib import Path

ML2G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML2G))
from eval.bootstrap import bootstrap_preds  # noqa: E402
from eval.check_preds import check_preds  # noqa: E402
from eval.metrics import evaluate_preds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--no-check', action='store_true', help='SMOKE ONLY (fake split cannot pass check_preds)')
    a = ap.parse_args()
    chk = None if a.no_check else check_preds(a.preds, strict=True)
    if chk is not None and not chk['ok']:
        print(json.dumps(chk, indent=1)); sys.exit(1)
    res = dict(split='val', source=a.preds, engine='ML2G eval/ (agent A, T-07)', check_preds=chk,
               metrics=evaluate_preds(a.preds, 'val'),
               ci_image=bootstrap_preds(a.preds, 'val', by_group=False, B=a.B),
               ci_group=None if a.no_check else bootstrap_preds(a.preds, 'val', by_group=True, B=a.B))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
