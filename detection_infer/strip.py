'''
STRIP: A Defence Against Trojan Attacks on Deep Neural Networks
This file is modified based on the following source:
link : https://github.com/Unispac/Fight-Poison-With-Poison/blob/master/other_cleansers/strip.py

@inproceedings{gao2019strip,
    title={Strip: A defence against trojan attacks on deep neural networks},
    author={Gao, Yansong and Xu, Change and Wang, Derui and Chen, Shiping and Ranasinghe, Damith C and Nepal, Surya},
    booktitle={Proceedings of the 35th Annual Computer Security Applications Conference},
    pages={113--125},
    year={2019}}

This file implements the (detection) defense method called STRIP.

basic sturcture for defense method:
    1. basic setting: args
    2. attack result(model, train data, test data)
    3. STRIP detection:
        a. mix up clean samples and record the entropy of prediction, and record smallest entropy and largest entropy as thresholds.
        b. mix up the tested samples and clean samples, and record the entropy.
        c. detection samples whose entropy exceeds the thresholds as poisoned.
    4. Record TPR and FPR, where the detected samples consist of 1000 clean samples and 9000 poisoned samples..
'''

import argparse
import json
import os,sys
import numpy as np
import torch
import torch.nn as nn
sys.path.append('../')
sys.path.append(os.getcwd())

from pprint import  pformat
import yaml
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
from defense.base import defense
import scipy
from utils.aggregate_block.train_settings_generate import argparser_criterion, argparser_opt_scheduler
from utils.trainer_cls import PureCleanModelTrainer
from utils.aggregate_block.fix_random import fix_random
from utils.per_input_scores import save_per_input_scores
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.log_assist import get_git_info
from utils.aggregate_block.dataset_and_transform_generate import dataset_and_transform_generate, get_input_shape, get_num_classes, get_transform
from utils.save_load_attack import load_attack_result
from utils.nCHW_nHWC import *
from torchvision.datasets import ImageFolder

import tqdm
import heapq
from PIL import Image
from utils.bd_dataset_v2 import dataset_wrapper_with_transform,xy_iter, prepro_cls_DatasetBD_v2
from utils.trainer_cls import Metric_Aggregator, PureCleanModelTrainer, all_acc, general_plot_for_epoch, given_dataloader_test
from collections import Counter
import copy
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import random
from sklearn import metrics

class STRIP():
    name: str = 'strip'

    def __init__(self, args, inspection_set, clean_set, model, strip_alpha: float = 0.5, N: int = 64, defense_fpr: float = 0.05, batch_size=128):

        self.args = args

        self.strip_alpha: float = strip_alpha
        self.N: int = N
        self.defense_fpr = defense_fpr

        self.inspection_set = inspection_set
        self.clean_set = clean_set

        self.model = model


    def cleanse(self):

        # choose a decision boundary with the test set
        clean_entropy = []
        clean_set_loader = DataLoader(self.clean_set, batch_size=128, shuffle=False)
        for i, (_input, _label) in enumerate(clean_set_loader):
            # _input, _label = _input.cuda(), _label.cuda()
            _input, _label = _input.to(self.args.device), _label.to(self.args.device)
            entropies = self.check(_input, _label, self.clean_set)
            for e in entropies:
                clean_entropy.append(e)
        clean_entropy = torch.FloatTensor(clean_entropy)

        clean_entropy, _ = clean_entropy.sort()
        print(len(clean_entropy))
        self.threshold_low = float(clean_entropy[int(self.defense_fpr * len(clean_entropy))])
        self.threshold_high = np.inf

        # now cleanse the inspection set with the chosen boundary
        inspection_set_loader = DataLoader(self.inspection_set, batch_size=128, shuffle=False)
        all_entropy = []
        for i, (_input, _label) in enumerate(inspection_set_loader):
            # _input, _label = _input.cuda(), _label.cuda()
            _input, _label = _input.to(self.args.device), _label.to(self.args.device)
            entropies = self.check(_input, _label, self.clean_set)
            for e in entropies:
                all_entropy.append(e)
        all_entropy = torch.FloatTensor(all_entropy)
        self.all_entropy = all_entropy.numpy().copy()

        suspicious_indices = torch.logical_or(all_entropy < self.threshold_low, all_entropy > self.threshold_high).nonzero().reshape(-1)
        return suspicious_indices.numpy()

    def check(self, _input: torch.Tensor, _label: torch.Tensor, source_set) -> torch.Tensor:
        _list = []

        samples = list(range(len(source_set)))
        random.shuffle(samples)
        samples = samples[:self.N]

        with torch.no_grad():

            for i in samples:
                X, Y = source_set[i]
                X = X.to(self.args.device)
                _test = self.superimpose(_input, X)
                entropy = self.entropy(_test).cpu().detach()
                _list.append(entropy)

        return torch.stack(_list).mean(0)

    def superimpose(self, _input1: torch.Tensor, _input2: torch.Tensor, alpha: float = None):
        if alpha is None:
            alpha = self.strip_alpha

        result = _input1 + alpha * _input2
        return result

    def entropy(self, _input: torch.Tensor) -> torch.Tensor:
        p = torch.nn.Softmax(dim=1)(self.model(_input)) + 1e-8
        return (-p * p.log()).sum(1)
    

class strip(defense):

    r'''STRIP: A Defence Against Trojan Attacks on Deep Neural Networks
    basic structure:

    1. config args, save_path, fix random seed
    2. load the backdoor attack data and backdoor test data
    3. strip detection

    4. test the result and get ASR, ACC, RC

    .. code-block:: python

        parser = argparse.ArgumentParser(description=sys.argv[0])
        strip.add_arguments(parser)
        args = parser.parse_args()
        strip_method = strip(args)
        if "result_file" not in args.__dict__:
            args.result_file = 'defense_test_badnet'
        elif args.result_file is None:
            args.result_file = 'defense_test_badnet'
        result = strip_method.detection(args.result_file)

    .. Note::


    Args:
        baisc args: in the base class
        clean_sample_num(int): number of clean sample given
        target_label(int): attack target class
    '''

    def __init__(self,args):
        with open(args.yaml_path, 'r') as f:
            defaults = yaml.safe_load(f)

        defaults.update({k:v for k,v in args.__dict__.items() if v is not None})

        args.__dict__ = defaults

        args.terminal_info = sys.argv

        args.num_classes = get_num_classes(args.dataset)
        args.input_height, args.input_width, args.input_channel = get_input_shape(args.dataset)
        args.img_size = (args.input_height, args.input_width, args.input_channel)
        args.dataset_path = f"{args.dataset_path}/{args.dataset}"
        if getattr(args, 'clean_sample_num', None) is None:
            args.clean_sample_num = args.num_classes * 10
        
        self.args = args

        if getattr(args, 'checkpoint_path', None) is not None or getattr(args, 'poisoned_data_path', None) is not None:
            self.set_paths(
                checkpoint_path=getattr(args, 'checkpoint_path', None),
                poisoned_data_path=getattr(args, 'poisoned_data_path', None),
                save_root=getattr(args, 'save_root', None),
                attack_name=getattr(args, 'attack_name', None),
                dataset_json=getattr(args, 'dataset_json', None),
            )
        elif 'result_file' in args.__dict__:
            if args.result_file is not None:
                self.set_result(args.result_file)

    def add_arguments(parser):
        parser.add_argument('--device', type=str, help='cuda, cpu')
        parser.add_argument("-pm","--pin_memory", type=lambda x: str(x) in ['True', 'true', '1'], help = "dataloader pin_memory")
        parser.add_argument("-nb","--non_blocking", type=lambda x: str(x) in ['True', 'true', '1'], help = ".to(), set the non_blocking = ?")
        parser.add_argument("-pf", '--prefetch', type=lambda x: str(x) in ['True', 'true', '1'], help='use prefetch')
        parser.add_argument('--amp', default = False, type=lambda x: str(x) in ['True','true','1'])

        parser.add_argument('--checkpoint_load', type=str, help='the location of load model')
        parser.add_argument('--checkpoint_save', type=str, help='the location of checkpoint where model is saved')
        parser.add_argument('--log', type=str, help='the location of log')
        parser.add_argument("--dataset_path", type=str, help='the location of data')
        parser.add_argument('--dataset', type=str, help='mnist, cifar10, cifar100, gtrsb, tiny') 
        parser.add_argument('--result_file', type=str, help='the location of result')
    
        parser.add_argument('--epochs', type=int)
        parser.add_argument('--batch_size', type=int)
        parser.add_argument("--num_workers", type=float)
        parser.add_argument('--lr', type=float)
        parser.add_argument('--lr_scheduler', type=str, help='the scheduler of lr')
        parser.add_argument('--steplr_stepsize', type=int)
        parser.add_argument('--steplr_gamma', type=float)
        parser.add_argument('--steplr_milestones', type=list)
        parser.add_argument('--model', type=str, help='resnet18')
        
        parser.add_argument('--client_optimizer', type=int)
        parser.add_argument('--sgd_momentum', type=float)
        parser.add_argument('--wd', type=float, help='weight decay of sgd')
        parser.add_argument('--frequency_save', type=int,
                        help=' frequency_save, 0 is never')

        parser.add_argument('--random_seed', type=int, help='random seed')
        parser.add_argument('--yaml_path', type=str, default="./config/detection/sentinet/cifar10.yaml", help='the path of yaml')
        parser.add_argument('--clean_sample_num', type=int)
        parser.add_argument('--csv_save_path', type=str)
        parser.add_argument('--target_label', type=int)
        parser.add_argument('--checkpoint_path', type=str, help='path to the model checkpoint or attack_result.pt')
        parser.add_argument('--poisoned_data_path', type=str, help='path to the poisoned dataset bundle or attack_result.pt')
        parser.add_argument('--save_root', type=str, help='root directory where detection results are saved')
        parser.add_argument('--attack_name', type=str, help='attack folder name used under save_root/dataset/')
        parser.add_argument('--dataset_json', type=str, help='path to an XAI_poisoning dataset.json; when given, the clean/poisoned test samples listed under test_set/poisoned_test_set are used for evaluation instead of a random subset, so results are comparable to that repo')

    def _resolve_bundle_path(self, bundle_path: str) -> str:
        if os.path.isdir(bundle_path):
            for candidate_name in ('attack_result.pt', 'poisoned_dataset.pt', 'dataset.pt', 'result.pt'):
                candidate_path = os.path.join(bundle_path, candidate_name)
                if os.path.isfile(candidate_path):
                    return candidate_path

            pt_files = [name for name in os.listdir(bundle_path) if name.endswith('.pt')]
            if len(pt_files) == 1:
                return os.path.join(bundle_path, pt_files[0])

            raise FileNotFoundError(f'Could not find a unique .pt file in {bundle_path}')

        return bundle_path

    def _load_state_dict(self, checkpoint_path: str):
        checkpoint_path = self._resolve_bundle_path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if isinstance(checkpoint, dict) and 'model' in checkpoint and isinstance(checkpoint['model'], dict):
            return checkpoint['model']

        if isinstance(checkpoint, dict):
            return checkpoint

        raise TypeError(f'Unsupported checkpoint format at {checkpoint_path}')

    def _infer_attack_name(self, source_path: str) -> str:
        normalized_path = os.path.normpath(source_path)
        if normalized_path.endswith('.pt'):
            return os.path.basename(os.path.dirname(normalized_path))
        return os.path.basename(normalized_path)

    def _derive_dataset_json_path(self, poisoned_data_path: str) -> Optional[str]:
        parts = os.path.normpath(poisoned_data_path).split(os.sep)
        if 'poisoned_data' not in parts:
            return None
        idx = parts.index('poisoned_data')
        candidate = os.sep.join(parts[:idx] + ['datasets'] + parts[idx + 1:-1] + ['dataset.json'])
        return candidate if os.path.isfile(candidate) else None

    @staticmethod
    def _flatten_index_dict(index_dict: Dict[str, List[int]]) -> List[int]:
        flat = []
        for indices in index_dict.values():
            flat.extend(int(i) for i in indices)
        return sorted(flat)

    def set_paths(self, checkpoint_path, poisoned_data_path, save_root, attack_name=None, dataset_json=None):
        if poisoned_data_path is None:
            raise ValueError('poisoned_data_path is required when using path-based mode')

        test_tran = get_transform(self.args.dataset, *([self.args.input_height, self.args.input_width]), train=False)

        if os.path.isdir(poisoned_data_path):
            bd_test_dataset = ImageFolder(poisoned_data_path)
            bd_test = dataset_wrapper_with_transform(bd_test_dataset, None, None)
        else:
            poisoned_bundle_path = self._resolve_bundle_path(poisoned_data_path)
            poisoned_bundle = torch.load(poisoned_bundle_path, map_location='cpu')
            bd_test = poisoned_bundle['bd_test']

        if checkpoint_path is not None:
            model_state = self._load_state_dict(checkpoint_path)
        else:
            if os.path.isdir(poisoned_data_path):
                raise ValueError('checkpoint_path is required when poisoned_data_path is a directory')
            model_state = poisoned_bundle['model']

        if save_root is None:
            raise ValueError('save_root is required when using path-based mode')

        attack_name = attack_name or self._infer_attack_name(poisoned_data_path)
        self.args.attack_name = attack_name
        self.args.checkpoint_path = checkpoint_path
        self.args.poisoned_data_path = poisoned_data_path
        self.args.save_root = save_root

        if dataset_json is None:
            dataset_json = self._derive_dataset_json_path(poisoned_data_path)
        elif not os.path.isfile(dataset_json):
            raise FileNotFoundError(f'dataset_json not found: {dataset_json}')
        self.args.dataset_json = dataset_json

        save_path = os.path.join(save_root, self.args.dataset, attack_name, 'strip_infer')
        os.makedirs(save_path, exist_ok=True)

        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = os.path.join(save_path, 'detection_info')
            os.makedirs(self.args.checkpoint_save, exist_ok=True)

        if self.args.log is None:
            self.args.log = os.path.join(save_path, 'log')
            os.makedirs(self.args.log, exist_ok=True)

        if os.path.isdir(poisoned_data_path):
            clean_setting = type('Args', (), {})()
            clean_setting.dataset = self.args.dataset
            clean_setting.dataset_path = self.args.dataset_path
            clean_setting.img_size = self.args.img_size
            train_dataset_without_transform, train_img_transform, train_label_transform, test_dataset_without_transform, test_img_transform, test_label_transform = dataset_and_transform_generate(clean_setting)
            clean_test_dataset = dataset_wrapper_with_transform(
                test_dataset_without_transform,
                test_img_transform,
                test_label_transform,
            )
            self.result = {
                'model': model_state,
                'bd_test': bd_test,
                'clean_test': clean_test_dataset,
            }
        else:
            poisoned_bundle['model'] = model_state
            self.result = poisoned_bundle

    def set_result(self, result_file):
        attack_file = 'record/' + result_file
        save_path = 'record/' + result_file + '/detection/strip_infer/'
        if not (os.path.exists(save_path)):
                os.makedirs(save_path) 
        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = save_path + 'detection_info/'
            if not (os.path.exists(self.args.checkpoint_save)):
                os.makedirs(self.args.checkpoint_save) 
                
        if self.args.log is None:
            self.args.log = save_path + 'log/'
            if not (os.path.exists(self.args.log)):
                os.makedirs(self.args.log)
        self.result = load_attack_result(attack_file + '/attack_result.pt')

    def set_trainer(self, model):
        self.trainer = PureCleanModelTrainer(
            model = model,
        )

    def set_logger(self):
        args = self.args
        logFormatter = logging.Formatter(
            fmt='%(asctime)s [%(levelname)-8s] [%(filename)s:%(lineno)d] %(message)s',
            datefmt='%Y-%m-%d:%H:%M:%S',
        )
        logger = logging.getLogger()

        fileHandler = logging.FileHandler(args.log + '/' + time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()) + '.log')
        fileHandler.setFormatter(logFormatter)
        logger.addHandler(fileHandler)

        consoleHandler = logging.StreamHandler()
        consoleHandler.setFormatter(logFormatter)
        logger.addHandler(consoleHandler)

        logger.setLevel(logging.INFO)
        logging.info(pformat(args.__dict__))

        try:
            logging.info(pformat(get_git_info()))
        except:
            logging.info('Getting git info fails.')
    
    def set_devices(self):
        self.device = self.args.device

    def get_features(data_loader, model):

        class_indices = []
        feats = []

        model.eval()
        with torch.no_grad():
            for i, (ins_data, ins_target) in enumerate(tqdm(data_loader)):
                ins_data = ins_data.cuda()
                _, x_features = model(ins_data, True)

                this_batch_size = len(ins_target)
                for bid in range(this_batch_size):
                    feats.append(x_features[bid].cpu().numpy())
                    class_indices.append(ins_target[bid].cpu().numpy())

        return feats, class_indices
    
    def cal(self, true, pred):
        TN, FP, FN, TP = confusion_matrix(true, pred).ravel()
        return TN, FP, FN, TP 
    def metrix(self, TN, FP, FN, TP):
        TPR = TP/(TP+FN) if (TP+FN) != 0 else 0
        FPR = FP/(FP+TN) if (FP+TN) != 0 else 0
        precision = TP/(TP+FP) if (TP+FP) != 0 else 0
        acc = (TP+TN)/(TN+FP+FN+TP) if (TN+FP+FN+TP) != 0 else 0
        return TPR, FPR, precision, acc
    
    def filtering(self):
        start = time.perf_counter()
        self.set_devices()
        fix_random(self.args.random_seed)

        ### a. load model, bd train data and transforms
        model = generate_cls_model(self.args.model,self.args.num_classes)
        model.load_state_dict(self.result['model'])
        if "," in self.device:
            model = torch.nn.DataParallel(
                model,
                device_ids=[int(i) for i in self.args.device[5:].split(",")]  # eg. "cuda:2,3,7" -> [2,3,7]
            )
            self.args.device = f'cuda:{model.device_ids[0]}'
            model.to(self.args.device)
            model.eval()
        else:
            model.to(self.args.device)
            model.eval()
        
        test_tran = get_transform(self.args.dataset, *([self.args.input_height,self.args.input_width]) , train = False)
        bd_test_dataset = self.result['bd_test'].wrapped_dataset
        if hasattr(bd_test_dataset, 'poison_indicator'):
            pindex = np.where(np.array(bd_test_dataset.poison_indicator) == 1)[0]
        else:
            pindex = np.arange(len(bd_test_dataset))

        clean_test_dataset = self.result['clean_test'].wrapped_dataset

        ### b. find a clean sample from test dataset
        images = []
        labels = []
        for img, label in clean_test_dataset:
            images.append(img)
            labels.append(label)
        class_idx_whole = []
        num = int(self.args.clean_sample_num / self.args.num_classes)
        if num == 0:
            num = 1
        for i in range(self.args.num_classes):
            class_idx_whole.append(np.random.choice(np.where(np.array(labels)==i)[0], num))
        image_c = []
        label_c = []
        class_idx_whole = np.concatenate(class_idx_whole, axis=0)
        image_c = [images[i] for i in class_idx_whole]
        label_c = [labels[i] for i in class_idx_whole]

        clean_dataset = xy_iter(image_c, label_c,transform=test_tran)

        ### load the exact clean/poisoned test indices used by the XAI_poisoning repo, if given,
        ### so that both frameworks are evaluated on identical samples
        dataset_json_path = getattr(self.args, 'dataset_json', None)
        xai_clean_indices = None
        xai_poisoned_indices = None
        if dataset_json_path is not None:
            with open(dataset_json_path, 'r', encoding='utf-8') as f:
                xai_dataset_json = json.load(f)
            xai_clean_indices = self._flatten_index_dict(xai_dataset_json['test_set'])
            xai_poisoned_indices = self._flatten_index_dict(xai_dataset_json['poisoned_test_set'])

        ### c. load training dataset with poison samples
        images_poison = []
        labels_poison = []
        if xai_poisoned_indices is not None:
            for i in xai_poisoned_indices:
                img, label, *other_info = bd_test_dataset[i]
                images_poison.append(img)
                labels_poison.append(label)
        else:
            for img, label,*other_info in bd_test_dataset:
                images_poison.append(img)
                labels_poison.append(label)

        ### d. combine poisoned samples with clean samples
        if xai_clean_indices is not None:
            images_clean = [images[i] for i in xai_clean_indices]
            labels_clean = [labels[i] for i in xai_clean_indices]
        else:
            num_detect_clean = min(len(images_poison), len(images))
            random_clean_index = np.random.choice(np.arange(len(images)), num_detect_clean, replace=False)
            images_clean = [images[i] for i in random_clean_index]
            labels_clean = [labels[i] for i in random_clean_index]
        detected_samples = images_poison + images_clean
        detected_labels = labels_poison + labels_clean
        
        train_dataset = xy_iter(detected_samples, detected_labels,transform=test_tran)
        worker = STRIP( args, train_dataset, clean_dataset, model, strip_alpha=1.0, N=100, defense_fpr=0.1, batch_size=128 )
        suspect_index = worker.cleanse()

        true_index = np.zeros(len(detected_samples))
        for i in range(len(true_index)):
            if i < len(labels_poison):
                true_index[i] = 1

        findex = np.zeros(len(detected_samples))
        for i in range(len(findex)):
            if i in suspect_index:
                findex[i] = 1

        tn, fp, fn, tp = self.cal(true_index, findex)
        save_per_input_scores(
            self.args.save_path, label=true_index, score=-worker.all_entropy, flagged=findex,
            score_definition='negative mean STRIP entropy over N superimpositions (flagged iff entropy < threshold_low)',
            entropy=worker.all_entropy,
        )
        TPR, FPR, precision, acc = self.metrix(tn, fp, fn, tp)
        recall = tp / (tp + fn) if tp + fn != 0 else 0
        fw1 = 2 * (precision * recall) / (precision + recall) if precision + recall != 0 else 0
        end = time.perf_counter()
        time_miniute = (end - start) / 60
        summary = {
            'dataset': self.args.dataset,
            'attack_name': getattr(self.args, 'attack_name', None) or getattr(self.args, 'result_file', None) or 'unknown',
            'record': getattr(self.args, 'result_file', None),
            'checkpoint_path': getattr(self.args, 'checkpoint_path', None),
            'poisoned_data_path': getattr(self.args, 'poisoned_data_path', None),
            'dataset_json': dataset_json_path,
            'used_fixed_sample_indices': dataset_json_path is not None,
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp),
            'TPR': float(TPR),
            'FPR': float(FPR),
            'precision': float(precision),
            'acc': float(acc),
            'recall': float(recall),
            'f1': float(fw1),
            'threshold_low': float(getattr(worker, 'threshold_low', float('nan'))),
            'threshold_high': None if np.isinf(getattr(worker, 'threshold_high', np.inf)) else float(getattr(worker, 'threshold_high', np.inf)),
            'clean_sample_num': int(self.args.clean_sample_num),
            'strip_alpha': float(worker.strip_alpha),
            'N': int(worker.N),
            'defense_fpr': float(worker.defense_fpr),
            'suspected_count': int(len(suspect_index)),
            'poisoned_count': int(len(images_poison)),
            'clean_detect_count': int(len(images_clean)),
            'elapsed_seconds': float(end - start),
            'elapsed_minutes': float(time_miniute),
        }

        summary_path = os.path.join(self.args.save_path, 'detection_result.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)

        return summary

                
    def detection(self,result_file):
        self.set_result(result_file)
        self.set_logger()
        result = self.filtering()
        return result

    def detection_from_paths(self, checkpoint_path, poisoned_data_path, save_root, attack_name=None, dataset_json=None):
        self.set_paths(checkpoint_path, poisoned_data_path, save_root, attack_name=attack_name, dataset_json=dataset_json)
        self.set_logger()
        result = self.filtering()
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=sys.argv[0])
    strip.add_arguments(parser)
    args = parser.parse_args()
    strip_method = strip(args)
    if args.checkpoint_path is not None or args.poisoned_data_path is not None or args.save_root is not None:
        result = strip_method.detection_from_paths(
            args.checkpoint_path,
            args.poisoned_data_path,
            args.save_root,
            attack_name=args.attack_name,
            dataset_json=args.dataset_json,
        )
    else:
        if "result_file" not in args.__dict__:
            args.result_file = 'defense_test_badnet'
        elif args.result_file is None:
            args.result_file = 'defense_test_badnet'
        result = strip_method.detection(args.result_file)
