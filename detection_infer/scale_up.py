"""SCALE-UP: An Efficient Black-box Input-level Backdoor Detection via Analyzing
Scaled Prediction Consistency (Guo et al., ICLR 2023).

Follows the BackdoorBox implementation (core/defenses/SCALE_UP.py):
  * each input is multiplied by every factor in scale_set ([3, 5, 7, 9, 11]) in
    PIXEL space and clipped to [0, 1] (here: de-normalise -> scale -> clip ->
    re-normalise, because this framework normalises in the transform);
  * SPC(x) = fraction of scaled copies whose predicted label equals the
    prediction on the original x. Higher SPC = more likely poisoned;
  * data-free decision (BackdoorBox default): flagged iff SPC >= threshold (0.5).
The data-limited variant (z-score of SPC w.r.t. the SPC of clean reference images,
computed against their ground-truth labels) is a monotone transform of SPC, so it
yields the same AUROC; it is saved as `spc_z` for reference.
"""
import os
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector


class ScaleUp(PoolDetector):
    FOLDER = 'scale_up_infer'
    DEFAULT_YAML = './config/detection/scale_up/default.yaml'
    DEFAULT_RULE = 'SPC >= 0.5 (BackdoorBox data-free default; the paper gives no value for T)'
    SCORE_DEFINITION = ('SCALE-UP scaled prediction consistency: fraction of pixel-scaled copies '
                        '(x*s clipped to [0,1], s in scale_set) predicted as the original label (flagged iff >= threshold)')

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--scale_set', type=float, nargs='+')
        p.add_argument('--threshold', type=float)

    @torch.no_grad()
    def spc(self, model, pool, reference_labels=None):
        a = self.args
        out = []
        offset = 0
        for x, _ in pool.loader():
            x = x.to(a.device)
            pred = model(x).argmax(1)
            ref = pred if reference_labels is None else \
                torch.as_tensor(reference_labels[offset:offset + len(x)], device=a.device)
            raw = self.denormalize(x)
            same = torch.zeros(len(x), device=a.device)
            for s in a.scale_set:
                same += (model(self.normalize(torch.clamp(raw * s, 0.0, 1.0))).argmax(1) == ref).float()
            out.append((same / len(a.scale_set)).cpu())
            offset += len(x)
        return torch.cat(out).numpy()

    def detect(self, model, pool):
        a = self.args
        spc = self.spc(model, pool)
        ref = self.clean_reference()
        ref_spc = self.spc(model, ref, reference_labels=np.array(ref.labels))
        mu, sd = float(ref_spc.mean()), float(ref_spc.std(ddof=1))
        flagged = spc >= a.threshold
        info = {'scale_set': list(map(float, a.scale_set)), 'threshold': float(a.threshold),
                'clean_ref_spc_mean': mu, 'clean_ref_spc_std': sd}
        return spc, flagged, {'spc_z': (spc - mu) / (sd + 1e-12)}, info


if __name__ == '__main__':
    ScaleUp.main()
