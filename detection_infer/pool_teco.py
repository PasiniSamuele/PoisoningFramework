"""TeCo (Liu et al., CVPR 2023) on the PoolDetector scaffolding (splits_v1).

Same score as detection_infer/teco.py: for each of 15 corruptions, the first
severity (1..5) at which the hard label differs from the prediction on the
original image (max = 6 if it never changes); the score is the standard
deviation of these 15 values. HIGH deviation = trigger.
  * default rule (paper, Eq. 4): flagged iff deviation > gamma = 1;
  * no clean reference is needed.
Corruption chaining: the authors' released code (CGCL-codes/TeCo,
BackdoorBench-v1.0-merge/defense/teco/teco.py, also copied into
detection_infer/teco.py) writes every corrupted image back into the same list,
so each corruption/severity is applied to the output of the previous one (all
75 passes chain). That is how the published TeCo numbers were produced, so it
is the default here (teco_mode: cumulative). teco_mode: independent applies
every corruption/severity to the original image, as the paper describes.
Corruptions run on CPU worker processes (seeded per image).
"""
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch
from torchvision import transforms

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector

CORRUPTIONS = ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur',
               'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast', 'elastic_transform', 'pixelate',
               'jpeg_compression']
SEVERITIES = (1, 2, 3, 4, 5)


def _corrupt_all(job):
    """All corruptions x severities of one uint8 HWC image -> (15*5,H,W,C) uint8.
    cumulative: each pass is applied to the previous pass's output (authors' code)."""
    from imagecorruptions import corrupt
    seed, img, cumulative = job
    out, cur = [], img
    for c_i, name in enumerate(CORRUPTIONS):
        for s in SEVERITIES:
            np.random.seed((seed * 1000 + c_i * 10 + s) % (2 ** 32))
            r = np.asarray(corrupt(cur if cumulative else img, corruption_name=name, severity=s))
            r = np.uint8(np.clip(r, 0, 255)).reshape(img.shape)
            out.append(r)
            if cumulative:
                cur = r
    return np.stack(out)


class PoolTeCo(PoolDetector):
    FOLDER = 'teco_infer'
    DEFAULT_YAML = './config/detection/v1/teco.yaml'
    SCORE_DEFINITION = 'TeCo std over 15 corruptions of the first severity that flips the prediction'
    DEFAULT_RULE = 'deviation > gamma = 1 (paper, Eq. 4)'

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--max', type=int)
        p.add_argument('--gamma', type=float)
        p.add_argument('--corruption_workers', type=int)
        p.add_argument('--corruption_chunk', type=int)
        p.add_argument('--teco_mode', type=str, choices=['cumulative', 'independent'])

    @torch.no_grad()
    def predict_u8(self, model, u8):
        a = self.args
        out = []
        for i in range(0, len(u8), a.batch_size):
            x = torch.from_numpy(u8[i:i + a.batch_size]).to(a.device).permute(0, 3, 1, 2).float() / 255.0
            out.append(model(self.normalize(x)).argmax(1).cpu())
        return torch.cat(out).numpy()

    def detect(self, model, pool):
        a = self.args
        rs = transforms.Resize((a.input_height, a.input_width))
        dev = np.zeros(len(pool))
        first_flip = np.zeros((len(pool), len(CORRUPTIONS)), dtype=np.int8)
        with get_context('fork').Pool(a.corruption_workers) as workers:
            for start in range(0, len(pool), a.corruption_chunk):
                idx = range(start, min(start + a.corruption_chunk, len(pool)))
                imgs = np.stack([np.array(rs(pool.images[i].convert('RGB')), dtype=np.uint8) for i in idx])
                orig = self.predict_u8(model, imgs)
                cor = np.stack(workers.map(_corrupt_all, [(a.random_seed * 10 ** 6 + i, imgs[k], a.teco_mode == 'cumulative')
                                                          for k, i in enumerate(idx)], chunksize=4))
                b, k = cor.shape[:2]
                pred = self.predict_u8(model, cor.reshape((b * k,) + cor.shape[2:])).reshape(b, len(CORRUPTIONS),
                                                                                             len(SEVERITIES))
                # sequence per corruption: [original, s1..s5]; first index i < max whose label != original
                seq = np.concatenate([np.repeat(orig[:, None, None], len(CORRUPTIONS), 1), pred], axis=2)
                changed = seq[:, :, :a.max] != seq[:, :, :1]
                ff = np.where(changed.any(2), changed.argmax(2), a.max)
                first_flip[list(idx)] = ff
                dev[list(idx)] = ff.std(1)
        info = {'max': a.max, 'gamma': a.gamma, 'teco_mode': a.teco_mode, 'corruptions': CORRUPTIONS}
        return dev, dev > a.gamma, {'first_flip': first_flip}, info


if __name__ == '__main__':
    PoolTeCo.main()
