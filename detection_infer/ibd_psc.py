"""IBD-PSC: Input-level Backdoor Detection via Parameter-oriented Scaling
Consistency (Hou et al., ICML 2024).

Follows the BackdoorBox implementation (core/defenses/IBD_PSC.py):
  * BN layers (BatchNorm2d) are indexed in named_modules() order and visited
    from the LAST one backwards; "scaling k layers" multiplies weight AND bias of
    the last k BN layers by `scale` (1.5); running statistics are untouched;
  * start layer: the smallest k in 1..L-1 for which the error rate of the k-scaled
    model on the clean reference set exceeds xi (0.6);
  * PSC(x) = mean over layer_index in [start, start+n) of the softmax probability
    of x's ORIGINAL predicted label under the model with the last
    (layer_index + 1) BN layers scaled (BackdoorBox's indexing, kept as is);
  * flagged iff PSC >= T (0.9). Higher PSC = more likely poisoned.
If no k reaches the error rate xi (BackdoorBox would crash), start = L - n is used
and `start_layer_fallback` is set in the result.
"""
import copy
import logging
import os
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector


class IbdPsc(PoolDetector):
    FOLDER = 'ibd_psc_infer'
    DEFAULT_YAML = './config/detection/ibd_psc/default.yaml'
    DEFAULT_RULE = 'PSC >= T = 0.9 (paper / BackdoorBox)'
    SCORE_DEFINITION = ('IBD-PSC parameter-oriented scaling consistency: mean softmax probability of the original '
                        'prediction over n models with the last BN layers amplified (flagged iff >= T)')

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--n', type=int)
        p.add_argument('--xi', type=float)
        p.add_argument('--T', type=float)
        p.add_argument('--scale', type=float)

    def scaled_model(self, model, k):
        """Copy of model with the last k BatchNorm2d layers' weight and bias multiplied by scale."""
        smodel = copy.deepcopy(model)
        bns = [m for m in smodel.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        for m in bns[len(bns) - min(k, len(bns)):]:
            m.weight.data *= self.args.scale
            m.bias.data *= self.args.scale
        return smodel.eval()

    def start_layer(self, model, ref, n_bn):
        labels = np.array(ref.labels)
        for k in range(1, n_bn):
            err = float((self.predict(self.scaled_model(model, k), ref) != labels).mean())
            logging.info(f'IBD-PSC: scaling last {k} BN layers -> clean error rate {err:.3f}')
            if err > self.args.xi:
                return k, False
        return max(n_bn - self.args.n, 1), True

    def detect(self, model, pool):
        a = self.args
        n_bn = sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
        ref = self.clean_reference()
        start, fallback = self.start_layer(model, ref, n_bn)
        logging.info(f'IBD-PSC: {n_bn} BN layers, start layer {start} (fallback={fallback})')

        orig_pred = self.predict(model, pool)
        psc = np.zeros(len(pool))
        for layer_index in range(start, start + a.n):
            probs = self.predict(self.scaled_model(model, layer_index + 1), pool, return_probs=True)
            psc += probs[np.arange(len(pool)), orig_pred]
        psc /= a.n
        info = {'n': a.n, 'xi': a.xi, 'T': a.T, 'scale': a.scale, 'n_bn_layers': n_bn,
                'start_layer': int(start), 'start_layer_fallback': bool(fallback)}
        return psc, psc >= a.T, {}, info


if __name__ == '__main__':
    IbdPsc.main()
