"""SentiNet (Chou et al., 2020) on the PoolDetector scaffolding (splits_v1).

Same algorithm as detection_infer/sentinet.py (BackdoorBench port):
  * GradCAM on `target_layer` for the predicted class; the salient region is
    mask = cam >= mask_cond;
  * the region of the input is pasted onto every clean reference image
    (input * mask + clean * (1 - mask)): `fooled` = fraction predicted as the
    input's label; and onto random noise ("inert pattern"): `avgconf` = mean
    max-softmax confidence;
  * score = avgconf (as in the earlier runs); default rule = avgconf > 0.9
    (BackdoorBench; the paper's fitted boundary is not specified precisely).
Differences from the BackdoorBench script (both are fixes, not design changes):
  * images are normalised with the model's own test normalisation; the script's
    Normalize indexed the WIDTH axis of CHW tensors, so the model saw almost
    un-normalised inputs for CIFAR-10/100 and SVHN;
  * the pasting/inference is vectorised on the GPU (same arithmetic).
Clean reference: ref_total (100, as the paper's X) images from val_set.
"""
import os
import sys

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from torchvision import transforms

sys.path.append(os.getcwd())
from detection_infer.pool_detector_base import PoolDetector


class PoolSentiNet(PoolDetector):
    FOLDER = 'sentinet_infer'
    DEFAULT_YAML = './config/detection/v1/sentinet.yaml'
    SCORE_DEFINITION = ('SentiNet average confidence on random-noise images with the GradCAM region of the input '
                        'pasted in')
    DEFAULT_RULE = 'avgconf > 0.9 (BackdoorBench; the paper boundary is not reproducible)'

    @staticmethod
    def add_method_arguments(p):
        p.add_argument('--target_layer', type=str)
        p.add_argument('--mask_cond', type=float)
        p.add_argument('--conf_threshold', type=float)
        p.add_argument('--sentinet_batch', type=int)

    def raw(self, images):
        """uint8 HWC tensors at the model resolution."""
        a = self.args
        rs = transforms.Resize((a.input_height, a.input_width))
        return torch.stack([torch.from_numpy(np.array(rs(img.convert('RGB')), dtype=np.uint8)) for img in images])

    def to_model(self, u8):
        """uint8 (B,H,W,C) -> normalised float (B,C,H,W)."""
        return self.normalize(u8.permute(0, 3, 1, 2).float() / 255.0)

    def detect(self, model, pool):
        a = self.args
        ref = self.clean_reference()
        ref_u8 = self.raw(ref.images).to(a.device)  # (N,H,W,C)
        layer = dict(model.named_modules())[a.target_layer]
        cam = GradCAM(model=model, target_layers=[layer], use_cuda=a.device.startswith('cuda'))

        gen = torch.Generator(device=a.device).manual_seed(a.random_seed)
        fooled, avgconf, preds = [], [], []
        n = len(pool)
        for start in range(0, n, a.batch_size):
            imgs = pool.images[start:start + a.batch_size]
            x_u8 = self.raw(imgs).to(a.device)
            x = self.to_model(x_u8)
            with torch.no_grad():
                pred = model(x).argmax(1)
            masks = torch.from_numpy(cam(input_tensor=x, targets=None) >= a.mask_cond).to(a.device)
            masks = masks.unsqueeze(-1).to(torch.uint8)  # (B,H,W,1)
            for j0 in range(0, len(x_u8), a.sentinet_batch):
                xs, ms, ps = x_u8[j0:j0 + a.sentinet_batch], masks[j0:j0 + a.sentinet_batch], pred[j0:j0 + a.sentinet_batch]
                b = len(xs)
                # input region pasted on every clean reference image
                add = xs[:, None] * ms[:, None] + ref_u8[None] * (1 - ms[:, None])          # (b,N,H,W,C)
                noise = torch.randint(0, 256, (b,) + tuple(ref_u8.shape), device=a.device, generator=gen,
                                      dtype=torch.uint8)
                inert = xs[:, None] * ms[:, None] + noise * (1 - ms[:, None])
                N = ref_u8.shape[0]
                with torch.no_grad():
                    y_add = model(self.to_model(add.reshape((-1,) + tuple(ref_u8.shape[1:])))).argmax(1).view(b, N)
                    conf = torch.softmax(model(self.to_model(inert.reshape((-1,) + tuple(ref_u8.shape[1:])))), 1)
                    conf = conf.max(1)[0].view(b, N)
                fooled.append((y_add == ps[:, None]).float().mean(1).cpu())
                avgconf.append(conf.mean(1).cpu())
            preds.append(pred.cpu())
        fooled, avgconf = torch.cat(fooled).numpy(), torch.cat(avgconf).numpy()
        model.zero_grad(set_to_none=True)
        info = {'target_layer': a.target_layer, 'mask_cond': a.mask_cond, 'conf_threshold': a.conf_threshold,
                'n_reference': len(ref)}
        return avgconf, avgconf > a.conf_threshold, {'fooled': fooled, 'predicted_label': torch.cat(preds).numpy()}, info


if __name__ == '__main__':
    PoolSentiNet.main()
