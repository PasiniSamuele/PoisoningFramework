"""Cognitive Distillation (CD): Distilling Cognitive Backdoor Patterns within an
Image (Huang et al., ICLR 2023), as an input-level detector on the XAI pool.

Re-uses the optimiser in detection_pretrain/cd.py (BackdoorBench port) unchanged:
for every input a 1-channel mask m is optimised (Adam, num_steps) to minimise
  |f(x*m + (1-m)*noise) - f(x)|_1 + gamma*|m|_p + beta*TV(m)
and the L1 norm of the final mask is recorded. Backdoor inputs need only a tiny
mask (the trigger), so a SMALL norm means poisoned.
  * score = -||m||_1 (higher = more likely poisoned);
  * decision: flagged iff ||m||_1 < mean - std of the masks of the clean
    reference images (the rule of the BackdoorBench script, whose comparison is
    inverted there: it flags masks ABOVE the threshold).
"""
import os
import sys

import numpy as np

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector
from detection_pretrain.cd import CognitiveDistillation


class CD(PoolDetector):
    FOLDER = 'cd_infer'
    DEFAULT_YAML = './config/detection/cd_infer/default.yaml'
    DEFAULT_RULE = 'mask L1 < mean - 1*std of clean reference masks (paper, gamma = 1)'
    SCORE_DEFINITION = ('Cognitive Distillation: negative L1 norm of the optimised input mask '
                        '(flagged iff norm < mean - std of clean reference masks)')

    @staticmethod
    def add_method_arguments(p):
        for k, t in (('cd_lr', float), ('cd_p', int), ('cd_gamma', float), ('cd_beta', float), ('cd_num_steps', int)):
            p.add_argument(f'--{k}', type=t)

    def masks(self, model, pool):
        a = self.args
        cd = CognitiveDistillation(a, lr=a.cd_lr, p=a.cd_p, gamma=a.cd_gamma, beta=a.cd_beta,
                                   num_steps=a.cd_num_steps, norm_only=True)
        out = []
        for x, _ in pool.loader():
            out.append(cd(model, x.to(a.device)).numpy().reshape(-1))
        model.zero_grad(set_to_none=True)
        return np.concatenate(out)

    def detect(self, model, pool):
        for p in model.parameters():
            p.requires_grad_(False)  # only the mask is optimised
        norms = self.masks(model, pool)
        ref_norms = self.masks(model, self.clean_reference())
        threshold = float(ref_norms.mean() - ref_norms.std())
        info = {k: getattr(self.args, k) for k in ('cd_lr', 'cd_p', 'cd_gamma', 'cd_beta', 'cd_num_steps')}
        info.update({'threshold': threshold, 'clean_ref_norm_mean': float(ref_norms.mean()),
                     'clean_ref_norm_std': float(ref_norms.std())})
        return -norms, norms < threshold, {'mask_l1': norms}, info


if __name__ == '__main__':
    CD.main()
