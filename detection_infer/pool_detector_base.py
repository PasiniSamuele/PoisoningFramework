"""Shared scaffolding for input-level detectors evaluated on the XAI_poisoning pool.

Every detector built on this class:
  * loads the backdoored model (--checkpoint_path) and the poisoned test images
    (--poisoned_data_path, ImageFolder) exactly like detection_infer/strip.py;
  * evaluates on the fixed pool listed in --dataset_json (poisoned_test_set
    first, then test_set), the same pool used by STRIP/SentiNet/TeCo/AC/Spectral;
  * may use a small clean reference set of ``clean_sample_num`` images
    (default 10 per class) drawn from the clean test split, EXCLUDING the
    pool's clean images;
  * writes <save_root>/<dataset>/<attack_name>/<FOLDER>/detection_result.json
    and per_input_scores.npz (see utils/per_input_scores.py).

Subclasses set FOLDER, DEFAULT_YAML, optionally add_method_arguments(), and
implement detect(model, pool, clean_ref) -> (score, flagged, extra_arrays, info).
"""
import argparse
import json
import logging
import os
import sys
import time
from pprint import pformat

import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

sys.path.append(os.getcwd())

from utils.aggregate_block.dataset_and_transform_generate import (dataset_and_transform_generate, get_input_shape,
                                                                   get_num_classes, get_transform,
                                                                   get_dataset_normalization,
                                                                   get_dataset_denormalization)
from utils.aggregate_block.fix_random import fix_random
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.bd_dataset_v2 import xy_iter
from utils.per_input_scores import save_per_input_scores


class Pool:
    """The evaluation pool plus helpers to iterate it as normalised tensors.

    split: 0 = evaluation (test fold), 1 = calibration (clean, scored only to set
    fixed-FPR thresholds). given_labels: the label a training-set cleanser would
    see (clean: true label, poisoned: the attack target class)."""

    def __init__(self, images, labels, is_poisoned, transform, batch_size, split=None, given_labels=None):
        self.images, self.labels = images, labels
        self.is_poisoned = np.asarray(is_poisoned, dtype=np.int8)
        self.transform, self.batch_size = transform, batch_size
        self.split = np.zeros(len(images), dtype=np.int8) if split is None else np.asarray(split, dtype=np.int8)
        self.given_labels = np.asarray(labels if given_labels is None else given_labels)

    def __len__(self):
        return len(self.images)

    def loader(self):
        return DataLoader(xy_iter(self.images, self.labels, transform=self.transform),
                          batch_size=self.batch_size, shuffle=False)


class PoolDetector:
    FOLDER = None        # e.g. 'scale_up_infer'
    DEFAULT_YAML = None  # e.g. './config/detection/scale_up/default.yaml'

    # ------------------------------------------------------------ arguments
    @classmethod
    def build_parser(cls):
        p = argparse.ArgumentParser(description=sys.argv[0])
        p.add_argument('--yaml_path', type=str, default=cls.DEFAULT_YAML)
        p.add_argument('--device', type=str)
        p.add_argument('--dataset', type=str)
        p.add_argument('--dataset_path', type=str)
        p.add_argument('--model', type=str)
        p.add_argument('--batch_size', type=int)
        p.add_argument('--random_seed', type=int)
        p.add_argument('--clean_sample_num', type=int, help='clean reference images (default 10 per class)')
        p.add_argument('--ref_per_class', type=int, help='split v1: clean reference images per class from val_set')
        p.add_argument('--ref_total', type=int, help='split v1: clean reference images in total from val_set (-1 = all)')
        p.add_argument('--max_calibration', type=int, help='split v1: score at most this many calibration_set images')
        p.add_argument('--target_class', type=int, help='attack target class (all2one), default 0')
        p.add_argument('--debug_limit', type=int, help='testing only: keep this many inputs of each kind')
        p.add_argument('--checkpoint_path', type=str, required=True)
        p.add_argument('--poisoned_data_path', type=str, required=True)
        p.add_argument('--dataset_json', type=str, required=True)
        p.add_argument('--save_root', type=str, required=True)
        p.add_argument('--attack_name', type=str, required=True)
        cls.add_method_arguments(p)
        return p

    @staticmethod
    def add_method_arguments(parser):
        pass

    def __init__(self, cli_args):
        with open(cli_args.yaml_path) as f:
            cfg = yaml.safe_load(f) or {}
        cfg.update({k: v for k, v in vars(cli_args).items() if v is not None})
        args = argparse.Namespace(**cfg)
        args.terminal_info = sys.argv
        args.num_classes = get_num_classes(args.dataset)
        args.input_height, args.input_width, args.input_channel = get_input_shape(args.dataset)
        args.img_size = (args.input_height, args.input_width, args.input_channel)
        args.dataset_path = f"{getattr(args, 'dataset_path', './data')}/{args.dataset}"
        if getattr(args, 'clean_sample_num', None) is None:
            args.clean_sample_num = args.num_classes * 10
        if not os.path.isfile(args.dataset_json):
            raise FileNotFoundError(f'dataset_json not found: {args.dataset_json}')
        args.save_path = os.path.join(args.save_root, args.dataset, args.attack_name, self.FOLDER)
        args.log = os.path.join(args.save_path, 'log')
        os.makedirs(args.log, exist_ok=True)
        self.args = args
        self.normalize = get_dataset_normalization(args.dataset)
        self.denormalize = get_dataset_denormalization(self.normalize)

    def set_logger(self):
        fmt = logging.Formatter(fmt='%(asctime)s [%(levelname)-8s] [%(filename)s:%(lineno)d] %(message)s',
                                datefmt='%Y-%m-%d:%H:%M:%S')
        logger = logging.getLogger()
        for h in (logging.FileHandler(os.path.join(self.args.log, time.strftime('%Y_%m_%d_%H_%M_%S') + '.log')),
                  logging.StreamHandler()):
            h.setFormatter(fmt)
            logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logging.info(pformat(vars(self.args)))

    # ------------------------------------------------------------ data
    @staticmethod
    def _flatten(index_dict):
        return sorted(int(i) for v in index_dict.values() for i in v)

    def load(self):
        a = self.args
        state = torch.load(a.checkpoint_path, map_location='cpu')
        if isinstance(state, dict) and isinstance(state.get('model'), dict):
            state = state['model']
        model = generate_cls_model(a.model, a.num_classes)
        model.load_state_dict(state)
        model.to(a.device).eval()

        clean_setting = argparse.Namespace(dataset=a.dataset, dataset_path=a.dataset_path, img_size=a.img_size)
        *_, test_wo_transform, _, _ = dataset_and_transform_generate(clean_setting)
        clean_images, clean_labels = [], []
        for img, label in test_wo_transform:
            clean_images.append(img)
            clean_labels.append(int(label))
        bd_test = ImageFolder(a.poisoned_data_path)
        target = int(getattr(a, 'target_class', None) or 0)
        tran = get_transform(a.dataset, a.input_height, a.input_width, train=False)
        self.clean_images, self.clean_labels, self.transform = clean_images, clean_labels, tran

        split = json.load(open(a.dataset_json))
        self.split_v1 = 'main' in split
        if self.split_v1:
            # splits_v1 layout: evaluate on main.test (test fold); clean reference from
            # main.dev.val_set; main.dev.calibration_set is scored to set fixed-FPR thresholds
            m = split['main']
            clean_idx = self._flatten(m['test']['clean'])
            poison_idx = self._flatten(m['test']['poisoned'])
            calib_idx = self._flatten(m['dev']['calibration_set'])
            cap = getattr(a, 'max_calibration', None)
            if cap and len(calib_idx) > cap:
                calib_idx = sorted(np.random.RandomState(a.random_seed).choice(calib_idx, cap, replace=False).tolist())
            self.ref_candidates = self._flatten(m['dev']['val_set'])
            lim = getattr(a, 'debug_limit', None)
            if lim:
                clean_idx, poison_idx, calib_idx = clean_idx[:lim], poison_idx[:lim], calib_idx[:lim]
        else:
            clean_idx = self._flatten(split['test_set'])
            poison_idx = self._flatten(split['poisoned_test_set'])
            calib_idx = []
            # clean reference: clean test images that are NOT in the pool
            in_pool = set(clean_idx)
            self.ref_candidates = [i for i in range(len(clean_images)) if i not in in_pool]

        images = [bd_test[i][0] for i in poison_idx] + [clean_images[i] for i in clean_idx + calib_idx]
        labels = [int(bd_test[i][1]) for i in poison_idx] + [clean_labels[i] for i in clean_idx + calib_idx]
        given = [target] * len(poison_idx) + [clean_labels[i] for i in clean_idx + calib_idx]
        is_poisoned = [1] * len(poison_idx) + [0] * (len(clean_idx) + len(calib_idx))
        split_flag = [0] * (len(poison_idx) + len(clean_idx)) + [1] * len(calib_idx)
        pool = Pool(images, labels, is_poisoned, tran, a.batch_size, split=split_flag, given_labels=given)
        logging.info(f'pool: {len(poison_idx)} poisoned + {len(clean_idx)} clean test, {len(calib_idx)} calibration; '
                     f'{len(self.ref_candidates)} reference candidates')
        return model, pool

    def clean_reference(self, by=None, model=None, per_class=None, total=None):
        """Clean reference images, sampled without replacement (seeded).

        Size: per_class / total arguments, else ref_per_class / ref_total from the
        config, else clean_sample_num // num_classes per class. total=-1 means all
        candidates. by='label' groups by ground-truth label; by='pred' by the model's
        prediction (as Beatrix does). Returns a Pool (is_poisoned all 0)."""
        a = self.args
        per_class = per_class if per_class is not None else getattr(a, 'ref_per_class', None)
        total = total if total is not None else getattr(a, 'ref_total', None)
        if per_class is None and total is None:
            per_class = max(1, a.clean_sample_num // a.num_classes)
        cand = np.array(self.ref_candidates)
        if by == 'pred':
            tmp = Pool([self.clean_images[i] for i in cand], [self.clean_labels[i] for i in cand], np.zeros(len(cand)),
                       self.transform, a.batch_size)
            group = self.predict(model, tmp)
        else:
            group = np.array([self.clean_labels[i] for i in cand])
        rng = np.random.RandomState(a.random_seed)
        if per_class is not None:
            chosen = []
            for c in range(a.num_classes):
                members = cand[group == c]
                if len(members):
                    chosen.extend(rng.choice(members, min(per_class, len(members)), replace=False).tolist())
        elif total < 0 or total >= len(cand):
            chosen = cand.tolist()
        else:
            chosen = sorted(rng.choice(cand, total, replace=False).tolist())
        imgs = [self.clean_images[i] for i in chosen]
        labs = [self.clean_labels[i] for i in chosen]
        ref = Pool(imgs, labs, np.zeros(len(chosen)), self.transform, a.batch_size)
        if by == 'pred':
            pos = {c: k for k, c in enumerate(cand.tolist())}
            ref.pred = np.array([group[pos[i]] for i in chosen], dtype=int)
        logging.info(f'clean reference: {len(ref)} images (per_class={per_class}, total={total}, by {by or "label"})')
        return ref

    @torch.no_grad()
    def predict(self, model, pool, return_probs=False):
        out = []
        for x, _ in pool.loader():
            out.append(torch.softmax(model(x.to(self.args.device)), 1).cpu())
        probs = torch.cat(out).numpy()
        return probs if return_probs else probs.argmax(1)

    # ------------------------------------------------------------ run
    def detect(self, model, pool):
        raise NotImplementedError

    def run(self):
        start = time.perf_counter()
        self.set_logger()
        fix_random(self.args.random_seed)
        model, pool = self.load()
        score, flagged, extra, info = self.detect(model, pool)
        flagged = np.asarray(flagged, dtype=np.int8)
        ev = pool.split == 0  # counts on the evaluation (test-fold) inputs only
        label = pool.is_poisoned[ev]

        tn, fp, fn, tp = confusion_matrix(label, flagged[ev], labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        elapsed = time.perf_counter() - start
        a = self.args
        summary = {
            'dataset': a.dataset, 'attack_name': a.attack_name, 'detector': self.FOLDER,
            'checkpoint_path': a.checkpoint_path, 'poisoned_data_path': a.poisoned_data_path,
            'dataset_json': a.dataset_json, 'used_fixed_sample_indices': True, 'split_v1': self.split_v1,
            'default_rule': getattr(self, 'DEFAULT_RULE', None),
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
            'TPR': float(tpr), 'FPR': float(fpr), 'precision': float(precision), 'recall': float(tpr),
            'acc': float((tp + tn) / len(label)), 'f1': float(f1),
            'suspected_count': int(flagged[ev].sum()), 'poisoned_count': int(label.sum()),
            'clean_detect_count': int((1 - label).sum()), 'calibration_count': int((pool.split == 1).sum()),
            'clean_sample_num': int(a.clean_sample_num),
            **info,
            'elapsed_seconds': float(elapsed), 'elapsed_minutes': float(elapsed / 60),
        }
        # npz: all scored inputs (evaluation + calibration), 'split' tells them apart
        save_per_input_scores(a.save_path, label=pool.is_poisoned, score=score, flagged=flagged,
                              score_definition=self.SCORE_DEFINITION, split=pool.split, **extra)
        with open(os.path.join(a.save_path, 'detection_result.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        logging.info(pformat(summary))
        return summary

    @classmethod
    def main(cls):
        args = cls.build_parser().parse_args()
        cls(args).run()
