"""STRIP (Gao et al., ACSAC 2019) on the PoolDetector scaffolding (splits_v1).

Same scoring as detection_infer/strip.py (BackdoorBench port of
Fight-Poison-With-Poison): every input is superimposed (x + alpha * x_clean, on
normalised tensors) with N clean reference images drawn at random for each
batch, and the score is the mean prediction entropy. LOW entropy = trojaned.
  * score = -entropy (higher = more likely poisoned);
  * default rule (paper): fit a normal distribution to the entropies of the
    clean reference (held-out clean images) and flag inputs whose entropy is
    below its 1% quantile (FRR = 1%);
  * the BackdoorBench rule (empirical 10% quantile of clean entropies) is saved
    as the extra array `flagged_backdoorbench`.
Clean reference: the whole val_set of the split (ref_total = -1).
"""
import os
import random
import sys

import numpy as np
import torch
from scipy.stats import norm

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector


class PoolStrip(PoolDetector):
    FOLDER = 'strip_infer'
    DEFAULT_YAML = './config/detection/v1/strip.yaml'
    SCORE_DEFINITION = 'negative mean STRIP entropy over N superimpositions with clean reference images'
    DEFAULT_RULE = 'entropy < 1% quantile of a normal fit to clean reference entropies (paper, FRR = 1%)'

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--strip_alpha', type=float)
        p.add_argument('--N', type=int)
        p.add_argument('--frr', type=float)

    @torch.no_grad()
    def entropies(self, model, pool, ref_tensors):
        a = self.args
        out = []
        for x, _ in pool.loader():
            x = x.to(a.device)
            samples = list(range(len(ref_tensors)))
            random.shuffle(samples)
            ent = torch.zeros(len(x), device=a.device)
            for i in samples[:a.N]:
                p = torch.softmax(model(x + a.strip_alpha * ref_tensors[i]), 1) + 1e-8
                ent += (-p * p.log()).sum(1)
            out.append((ent / min(a.N, len(samples))).cpu())
        return torch.cat(out).numpy()

    def detect(self, model, pool):
        a = self.args
        ref = self.clean_reference()
        ref_tensors = torch.stack([ref.transform(img) for img in ref.images]).to(a.device)
        ref_ent = self.entropies(model, ref, ref_tensors)
        ent = self.entropies(model, pool, ref_tensors)
        mu, sd = float(ref_ent.mean()), float(ref_ent.std())
        thr = float(norm.ppf(a.frr, loc=mu, scale=sd))
        thr_bb = float(np.sort(ref_ent)[int(0.1 * len(ref_ent))])
        info = {'N': a.N, 'strip_alpha': a.strip_alpha, 'frr': a.frr, 'threshold': thr,
                'clean_ref_entropy_mean': mu, 'clean_ref_entropy_std': sd, 'n_reference': len(ref),
                'threshold_backdoorbench': thr_bb}
        return -ent, ent < thr, {'entropy': ent, 'flagged_backdoorbench': (ent < thr_bb).astype(np.int8)}, info


if __name__ == '__main__':
    PoolStrip.main()
