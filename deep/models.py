"""Group model (EfficientNet-B7 NS + CBAM + Linear head) loaded from a checkpoint.

cbam_model.py is a byte-identical copy of ProjectDR2026/src/training/model.py.
"""
import hashlib
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from cbam_model import APTOSModel  # noqa: E402



def _stage1_path():
    """Stage-1 checkpoint: key 'stage1_checkpoint' (env ML2G_STAGE1_CHECKPOINT or local_paths.json),
    else the original DGX location."""
    try:
        root = HERE.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from common import io
        p = io.get_path('stage1_checkpoint', required=False)
        if p:
            return p
    except Exception:
        pass
    return Path.home() / 'Projects/USTH/ProjectDR2026/src/experiments/Stage1_Pretrain_B7_CBAM/stage1_best.pth'


STAGE1 = _stage1_path()
STAGE1_SHA256 = '24302d2f586163eacca001d35819353825697326b0c592d6869e19fc67d2aebc'
TIMM_NAME = 'tf_efficientnet_b7_ns'


def sha256(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(bufsize), b''):
            h.update(b)
    return h.hexdigest()


def build(checkpoint=STAGE1, check_sha=True):
    """APTOSModel(B7 NS, CBAM, Linear(2560->1)) with a strict state-dict load."""
    if check_sha and Path(checkpoint) == STAGE1:
        assert sha256(checkpoint) == STAGE1_SHA256, 'Stage-1 checkpoint changed'
    m = APTOSModel(model_name=TIMM_NAME, num_classes=1, pretrained=False, use_cbam=True)
    sd = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(sd, dict) and 'model' in sd and not any(k.startswith('encoder.') for k in sd):
        sd = sd['model']
    m.load_state_dict(sd, strict=True)
    return m


def pooled_features(m, x):
    """T-09 feature: CBAM output after global average pooling (2560-d)."""
    f = m.cbam(m.encoder.forward_features(x))
    return F.adaptive_avg_pool2d(f, 1).flatten(1)


def set_mem_cap(cap_gb):
    """Inner CUDA cap: fraction of device memory = cap_gb / total."""
    if cap_gb and torch.cuda.is_available():
        tot = torch.cuda.get_device_properties(0).total_memory
        frac = min(0.95, cap_gb * 2**30 / tot)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        return frac
    return None


def rss_anon_gb():
    try:
        for line in open(f'/proc/{os.getpid()}/status'):
            if line.startswith('RssAnon:'):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float('nan')
