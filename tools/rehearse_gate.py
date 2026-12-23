"""End-to-end rehearsal of T-16/T-17 on SYNTHETIC labels (no real test label is read).

    python -m tools.rehearse_gate

Copies the tracked code into a sandbox under logs/, replaces every grade by a random
synthetic grade (seed 7), writes three fake preds files (score = fake grade + noise,
val-fitted thresholds), commits, then checks that: test scoring is refused before the gate;
open_gate --dry-run passes; open_gate refuses without --confirm; the gate opens once and
refuses a second time; final_table runs; a preds file edited after the gate is refused.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CODE = ["common", "eval", "gate", "stats", "classical", "splits/__init__.py", "splits/make_split.py", "splits/split_ids.csv"]


def run(cmd, cwd, env, expect_ok=True):
    r = subprocess.run([sys.executable, "-m", *cmd], cwd=cwd, env=env, capture_output=True, text=True)
    ok = r.returncode == 0
    if ok != expect_ok:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"rehearsal step {' '.join(cmd)}: expected ok={expect_ok}, got returncode {r.returncode}")
    return r


def main():
    (REPO / "logs").mkdir(exist_ok=True)
    box = Path(tempfile.mkdtemp(prefix="rehearsal_", dir=REPO / "logs"))
    try:
        for c in CODE:
            src = REPO / c
            dst = box / c
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "OPENED.json", "out"))
            else:
                shutil.copy2(src, dst)
        ids = pd.read_csv(REPO / "splits" / "split_ids.csv", dtype=str)
        rng = np.random.default_rng(7)
        fake = rng.choice(5, len(ids), p=[0.49, 0.1, 0.27, 0.05, 0.09])
        pd.DataFrame({"id_code": ids.image_id, "diagnosis": fake}).to_csv(box / "fake_labels.csv", index=False)
        ids.insert(1, "grade", fake)
        ids.to_csv(box / "splits" / "all_ids.csv", index=False)
        (box / "local_paths.json").write_text(json.dumps({"aptos_labels_csv": str(box / "fake_labels.csv")}))
        ev = ids[ids.split != "train"].reset_index(drop=True)
        (box / "preds").mkdir()
        env = dict(os.environ, ML2G_LOCAL_PATHS=str(box / "local_paths.json"), PYTHONPATH=str(box))
        env.pop("ML2G_GATE_DIR", None)
        proto = json.loads((box / "gate" / "protocol.json").read_text())
        names = list(proto["methods"]) + list(proto.get("extension_methods", {}))
        noise_of = {"svm": 0.8, "rf": 0.9, "b7_finetune": 0.5}
        for name in names:
            noise = noise_of.get(name, 1.0)
            s = ev.grade.values + rng.normal(0, noise, len(ev))
            pd.DataFrame({"image_id": ev.image_id, "split": ev.split, "true_grade": ev.grade, "score": s,
                          "pred_grade": 0}).to_csv(box / "preds" / f"{name}.csv", index=False)
            run(["eval.thresholds", f"preds/{name}.csv", "--write", "--apply"], box, env)
        run(["eval.check_preds", "--strict", *[f"preds/{n}.csv" for n in names]], box, env)
        run(["eval.metrics", "preds/svm.csv", "--split", "val"], box, env)
        r = run(["eval.metrics", "preds/svm.csv", "--split", "test"], box, env, expect_ok=False)
        assert "SealedTestError" in r.stderr, r.stderr[-500:]
        run(["eval.bootstrap", "preds/svm.csv", "--vs", "preds/rf.csv", "--split", "test", "--B", "50"], box, env, expect_ok=False)
        run(["eval.final_table"], box, env, expect_ok=False)
        subprocess.run(["git", "init", "-q"], cwd=box, check=True)
        subprocess.run(["git", "add", *sorted(proto["protocol_files"])], cwd=box, check=True)
        subprocess.run(["git", "-c", "user.name=rehearsal", "-c", "user.email=r@example.invalid", "commit", "-q", "-m", "rehearsal"],
                       cwd=box, check=True)
        run(["gate.open_gate", "--dry-run"], box, env)
        run(["gate.open_gate"], box, env, expect_ok=False)
        assert not (box / "gate" / "OPENED.json").exists()
        run(["gate.open_gate", "--confirm", "OPEN TEST ONCE"], box, env)
        run(["gate.open_gate", "--confirm", "OPEN TEST ONCE"], box, env, expect_ok=False)
        r = run(["eval.final_table"], box, env)
        out = box / "results" / "final"
        made = sorted(p.name for p in out.iterdir())
        for f in ("main_table.csv", "paired.csv", "confusion_svm.csv", "confusion_matrices.png", "final_table.md"):
            assert f in made, made
        main_t = pd.read_csv(out / "main_table.csv")
        assert len(main_t) == 3 and (main_t.qwk_ci_low <= main_t.qwk).all() and (main_t.qwk <= main_t.qwk_ci_high).all()
        p = pd.read_csv(box / "preds" / "rf.csv")
        p.loc[p.split == "test", "score"] += 0.001
        p.to_csv(box / "preds" / "rf.csv", index=False)
        run(["eval.final_table"], box, env, expect_ok=False)
        run(["eval.metrics", "preds/rf.csv", "--split", "test"], box, env, expect_ok=False)
        print("rehearsal PASS: seal before gate, dry run, confirm flag, open-once, final table, post-gate edit refused")
        print("sandbox outputs:", made)
    finally:
        shutil.rmtree(box, ignore_errors=True)


if __name__ == "__main__":
    main()
