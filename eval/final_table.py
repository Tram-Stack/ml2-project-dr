"""T-17 final test evaluation. Runs only after the gate (gate/OPENED.json).

    python -m eval.final_table [--out results/final]

Refuses unless: the receipt exists, the current protocol hash equals the locked one, and
every preds file is byte-identical to its locked hash. Outputs (all numbers come from here):
  main_table.csv          3 rows (protocol 'methods'): test QWK/accuracy/macro-F1/RMSE + 95% CI
                          (image bootstrap) + QWK CI by near-duplicate group, + val QWK/RMSE
  extension_table.csv     same for 'extension_methods' (if any)
  paired.csv              paired bootstrap differences (all 4 metrics) for protocol pairs and
                          every extension method vs 'extension_reference'
  sensitivity_no_eyepacs.csv  test metrics without images that touch EyePACS (Stage-1 data)
  confusion_<method>.csv  5x5 test confusion matrices (rows true, cols predicted)
  confusion_matrices.png  all confusion matrices
  final_table.md          tables rendered from the CSVs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.io import REPO, load_ids
from eval import gate
from eval.bootstrap import bootstrap_ci, paired_bootstrap
from eval.metrics import METRICS, all_metrics, confusion, load_split

METRIC_NAMES = list(METRICS)


def _verify_gate(proto) -> dict:
    from gate.open_gate import protocol_hash

    r = gate.read_receipt()
    if r is None:
        raise gate.SealedTestError("T-17 runs only after the gate: gate/OPENED.json missing")
    phash, _ = protocol_hash(proto)
    if phash != r["protocol_sha256"]:
        raise gate.SealedTestError("protocol files changed after the gate (protocol hash mismatch)")
    return r


def _row(name, path, groups_of, cfg):
    te = load_split(path, "test")
    va = load_split(path, "val")
    y, p, s = te.true_grade.values, te.pred_grade.values, te.score.values
    ci = bootstrap_ci(y, p, s, B=cfg["B"], seed=cfg["seed"], alpha=cfg["alpha"])
    gci = bootstrap_ci(y, p, s, metrics=["qwk"], B=cfg["B"], seed=cfg["seed"], alpha=cfg["alpha"],
                       groups=groups_of(te.image_id))
    row = {"method": name, "n_test": len(te)}
    for m in METRIC_NAMES:
        row[m] = ci[m]["point"]
        row[f"{m}_ci_low"] = ci[m]["ci_low"]
        row[f"{m}_ci_high"] = ci[m]["ci_high"]
    row["qwk_group_ci_low"] = gci["qwk"]["ci_low"]
    row["qwk_group_ci_high"] = gci["qwk"]["ci_high"]
    vm = all_metrics(va.true_grade.values, va.pred_grade.values, va.score.values)
    row["val_qwk"], row["val_rmse"] = vm["qwk"], vm["rmse"]
    return row, te


def _fmt(df, cols):
    lines = ["| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{r[c]:.3f} [{r[c + '_ci_low']:.3f}, {r[c + '_ci_high']:.3f}]" for c in cols]
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _plot_confusions(cms, out):
    from stats import style

    style.apply()
    import matplotlib.pyplot as plt

    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.7), squeeze=False)
    for ax, (name, cm) in zip(axes[0], cms.items()):
        rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if rown[i, j] > 0.55 else style.INK)
        ax.set_title(name, loc="left")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("predicted grade")
        ax.grid(False)
    axes[0][0].set_ylabel("true grade")
    fig.suptitle("Test confusion matrices (counts; shading = row-normalised)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    style.save(fig, out / "confusion_matrices.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "results" / "final"))
    a = ap.parse_args(argv)
    from gate.open_gate import load_protocol

    proto = load_protocol()
    _verify_gate(proto)
    gate.assert_can_score("test")
    cfg = proto["bootstrap"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = load_ids().set_index("image_id")
    groups_of = lambda image_ids: ids.loc[list(image_ids), "group"].values  # noqa: E731
    tables, tests, cms = {}, {}, {}
    for key in ("methods", "extension_methods"):
        rows = []
        for name, p in proto.get(key, {}).items():
            row, te = _row(name, REPO / p, groups_of, cfg)
            rows.append(row)
            tests[name] = te
            cms[name] = confusion(te.true_grade.values, te.pred_grade.values)
            pd.DataFrame(cms[name], index=[f"true_{i}" for i in range(5)],
                         columns=[f"pred_{j}" for j in range(5)]).to_csv(out / f"confusion_{name}.csv")
        tables[key] = pd.DataFrame(rows)
    tables["methods"].to_csv(out / "main_table.csv", index=False)
    if len(tables["extension_methods"]):
        tables["extension_methods"].to_csv(out / "extension_table.csv", index=False)
    pairs = [tuple(x) for x in proto["paired_comparisons"]]
    pairs += [(e, proto["extension_reference"]) for e in proto.get("extension_methods", {})]
    prow = []
    for x, y in pairs:
        A, B_ = tests[x], tests[y]
        if A.image_id.tolist() != B_.image_id.tolist():
            raise ValueError(f"{x} and {y} are not on the same test images")
        for m in METRIC_NAMES:
            r = paired_bootstrap(A.true_grade.values, A.pred_grade.values, A.score.values,
                                 B_.pred_grade.values, B_.score.values, metric=m,
                                 B=cfg["B"], seed=cfg["seed"], alpha=cfg["alpha"])
            prow.append({"a": x, "b": y, "metric": m, "a_value": r["a"], "b_value": r["b"], "diff": r["diff"],
                         "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_two_sided": r["p_two_sided"], "n": r["n"]})
    paired = pd.DataFrame(prow)
    paired.to_csv(out / "paired.csv", index=False)
    srows = []
    for name, te in tests.items():
        keep = ~ids.loc[te.image_id, "touches_eyepacs"].values
        d = te[keep]
        srows.append({"method": name, "n_test": int(keep.sum()),
                      **all_metrics(d.true_grade.values, d.pred_grade.values, d.score.values)})
    pd.DataFrame(srows).to_csv(out / "sensitivity_no_eyepacs.csv", index=False)
    _plot_confusions(cms, out)
    md = ["# Final test results (generated by eval/final_table.py)", "",
          f"Bootstrap: B={cfg['B']}, seed={cfg['seed']}, 95% percentile CI, image resampling.", "",
          "## Main table", "", _fmt(tables["methods"], METRIC_NAMES), ""]
    if len(tables["extension_methods"]):
        md += ["## Extension", "", _fmt(tables["extension_methods"], METRIC_NAMES), ""]
    md += ["## Paired bootstrap (QWK)", "", "| A | B | diff A-B | 95% CI | p |", "|---|---|---|---|---|"]
    for _, r in paired[paired.metric == "qwk"].iterrows():
        md.append(f"| {r['a']} | {r['b']} | {r['diff']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_two_sided']:.4f} |")
    (out / "final_table.md").write_text("\n".join(md) + "\n")
    (out / "RUN.json").write_text(json.dumps({"receipt_protocol_sha256": gate.read_receipt()["protocol_sha256"]}, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
