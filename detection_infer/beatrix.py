"""Beatrix: The "Beatrix" Resurrections: Robust Backdoor Detection via Gram
Matrices (Ma et al., NDSS 2023), as an input-level detector on the XAI pool.

Re-uses Feature_Correlations / threshold_determine from
detection_pretrain/beatrix.py (BackdoorBench port) unchanged:
  * features: output of `target_layer` (default layer4, the last conv block);
  * Gram-matrix statistics of orders 1..8; for every predicted class c, the
    median +/- 10*MAD of the clean reference images predicted as c define the
    normal range, and the deviation of an input is how far its Gram features
    fall outside it;
  * per-class threshold = 95th percentile of clean deviations (5-fold on the
    clean reference); flagged iff deviation > threshold.
  * score = deviation - threshold of the input's predicted class, so that
    score > 0 <=> flagged (higher = more likely poisoned).
The clean reference is drawn per PREDICTED class, as in the original. A class
with fewer than `min_class_ref` (5) clean reference images uses the whole clean
reference instead (counted in `n_fallback_inputs`).
The BackdoorBench script's target-label identification (KMMD) is not needed for
input-level detection and is omitted.
"""
import logging
import os
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector
from detection_pretrain.beatrix import Feature_Correlations, threshold_determine


class Beatrix(PoolDetector):
    FOLDER = 'beatrix_infer'
    DEFAULT_YAML = './config/detection/beatrix_infer/default.yaml'
    DEFAULT_RULE = 'deviation > 95th percentile of clean deviations of the predicted class (paper)'
    SCORE_DEFINITION = ('Beatrix Gram-matrix deviation (orders 1..8) from the clean reference of the predicted class, '
                        'minus that class 95th-percentile clean threshold (flagged iff > 0)')
    ORDERS = [1, 2, 3, 4, 5, 6, 7, 8]

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--target_layer', type=str)
        p.add_argument('--min_class_ref', type=int)
        p.add_argument('--deviation_chunk', type=int)

    @torch.no_grad()
    def features(self, model, pool):
        store = {}
        layer = dict(model.named_modules())[self.args.target_layer]
        hook = layer.register_forward_hook(lambda m, i, o: store.__setitem__('f', o.detach().cpu()))
        feats, preds = [], []
        for x, _ in pool.loader():
            preds.append(model(x.to(self.args.device)).argmax(1).cpu())
            feats.append(store['f'])
        hook.remove()
        return torch.cat(feats), torch.cat(preds).numpy()

    def deviations(self, ood, feats):
        c = self.args.deviation_chunk
        return np.concatenate([ood.get_deviations_([feats[i:i + c]]) for i in range(0, len(feats), c)])[:, 0]

    def detect(self, model, pool):
        a = self.args
        ref = self.clean_reference(by='pred', model=model)
        ref_feats, ref_pred = self.features(model, ref)
        pool_feats, pool_pred = self.features(model, pool)
        ood = Feature_Correlations(POWER_list=self.ORDERS, mode='mad')

        score = np.zeros(len(pool))
        flagged = np.zeros(len(pool), dtype=bool)
        fallback = np.zeros(len(pool), dtype=np.int8)
        thresholds = {}
        rng_state = np.random.get_state()
        for c in np.unique(pool_pred):
            idx = np.where(pool_pred == c)[0]
            clean_c = ref_feats[ref_pred == c]
            if len(clean_c) < a.min_class_ref:
                clean_c = ref_feats
                fallback[idx] = 1
            # threshold_determine expects shuffled clean features (as in the original)
            perm = np.random.RandomState(a.random_seed + int(c)).permutation(len(clean_c))
            clean_c = clean_c[perm]
            t95, _ = threshold_determine(clean_c, ood)
            ood.train(in_data=[clean_c])
            dev = self.deviations(ood, pool_feats[idx])
            score[idx] = dev - t95
            flagged[idx] = dev > t95
            thresholds[int(c)] = float(t95)
        np.random.set_state(rng_state)
        logging.info(f'Beatrix thresholds per predicted class: {thresholds}')
        info = {'target_layer': a.target_layer, 'orders': self.ORDERS, 'threshold_percentile': 95,
                'n_fallback_inputs': int(fallback.sum())}
        return score, flagged, {'predicted_label': pool_pred, 'ref_fallback': fallback}, info


if __name__ == '__main__':
    Beatrix.main()
