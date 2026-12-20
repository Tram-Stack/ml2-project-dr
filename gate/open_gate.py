"""T-16 gate: lock the protocol and open the test split exactly once.

    python -m gate.open_gate --dry-run                       # rehearsal, writes nothing
    python -m gate.open_gate --confirm "OPEN TEST ONCE"      # writes gate/OPENED.json

Refuses when: OPENED.json already exists; a preds file listed in gate/protocol.json is
missing or fails eval.check_preds (strict); a protocol file is untracked or has uncommitted
changes in git. The receipt stores the VN/UTC time, the protocol hash (sha256 over the sorted
'path sha256' lines of protocol_files), every protocol file hash, the sha256 of each preds
file and threshold sidecar, the all_ids.csv hash and the git HEAD. No metric is computed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

from common.io import ALL_IDS_CSV, REPO, load_ids, vn_now
from eval.check_preds import check_preds
from eval.gate import receipt_path, rel, sha256_file
from eval.thresholds import sidecar_path

CONFIRM = "OPEN TEST ONCE"


def load_protocol() -> dict:
    return json.loads((REPO / "gate" / "protocol.json").read_text())


def protocol_hash(proto: dict) -> tuple[str, dict]:
    files = {f: sha256_file(REPO / f) for f in sorted(proto["protocol_files"])}
    blob = "".join(f"{f} {h}\n" for f, h in files.items())
    return hashlib.sha256(blob.encode()).hexdigest(), files


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def preds_files(proto: dict) -> dict:
    out = dict(proto["methods"])
    out.update(proto.get("extension_methods", {}))
    return out


def preflight(proto: dict) -> list[str]:
    problems = []
    for f in proto["protocol_files"]:
        if not (REPO / f).is_file():
            problems.append(f"protocol file missing: {f}")
            continue
        try:
            git("ls-files", "--error-unmatch", f)
        except subprocess.CalledProcessError:
            problems.append(f"protocol file not tracked in git: {f}")
    dirty = git("status", "--porcelain", "--", *proto["protocol_files"]).strip()
    if dirty:
        problems.append(f"uncommitted changes in protocol files:\n{dirty}")
    ids = load_ids()
    for name, p in preds_files(proto).items():
        path = REPO / p
        if not path.is_file():
            problems.append(f"{name}: preds file missing ({p})")
            continue
        r = check_preds(path, strict=True, ids=ids)
        if not r["ok"]:
            problems.append(f"{name}: check_preds FAIL: {r['errors']}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rp = receipt_path()
    if rp.exists():
        sys.exit(f"refused: gate already opened ({rel(rp)}); the test split is opened only once")
    proto = load_protocol()
    problems = preflight(proto)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit("refused: fix the problems above before opening the gate")
    phash, pfiles = protocol_hash(proto)
    preds = {rel(REPO / p): sha256_file(REPO / p) for p in preds_files(proto).values()}
    sidecars = {rel(sidecar_path(REPO / p)): sha256_file(sidecar_path(REPO / p))
                for p in preds_files(proto).values() if sidecar_path(REPO / p).is_file()}
    receipt = {
        "opened_at_vn": vn_now(),
        "opened_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": phash,
        "protocol_files_sha256": pfiles,
        "preds_sha256": preds,
        "thresholds_sha256": sidecars,
        "all_ids_sha256": sha256_file(ALL_IDS_CSV),
        "git_head": git("rev-parse", "HEAD").strip(),
        "methods": proto["methods"],
        "extension_methods": proto.get("extension_methods", {}),
    }
    if a.dry_run:
        print(json.dumps(receipt, indent=2))
        print("dry run: all checks pass; nothing written")
        return
    if a.confirm != CONFIRM:
        sys.exit(f'refused: pass --confirm "{CONFIRM}" to open the test split')
    rp.parent.mkdir(parents=True, exist_ok=True)
    with open(rp, "x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print(f"gate opened: {rel(rp)} protocol {phash}")


if __name__ == "__main__":
    main()
