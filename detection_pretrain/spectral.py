# MIT License

# Copyright (c) 2017 Brandon Tran and Jerry Li

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

'''
Spectral Signatures in Backdoor Attacks
This file is modified based on the following source:
link : https://github.com/MadryLab/backdoor_data_poisoning.

@article{tran2018spectral,
        title={Spectral signatures in backdoor attacks},
        author={Tran, Brandon and Li, Jerry and Madry, Aleksander},
        journal={Advances in neural information processing systems},
        volume={31},
        year={2018}}

The defense method is called Spectral.

The update include:
    1. data preprocess and dataset setting
    2. model setting
    3. args and config
    4. save process
    5. new standard: robust accuracy
    6. use the PyTorch environment instead of TensorFlow
    7. add some addtional backbone such as resnet18 and vgg19
    8. the poison ratio can also be preset when the data for each category is small
basic sturcture for defense method:
    1. basic setting: args
    2. attack result(model, train data, test data)
    3. Spectral defense:
        a. prepare the model and dataset
        b. get the activation as representation for each data
        c. detect the backdoor data by the SVD decomposition
    4. Record TPR and FPR.



'''
import argparse
import copy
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
from typing import Dict, List, Optional
from defense.base import defense

from utils.aggregate_block.train_settings_generate import argparser_criterion, argparser_opt_scheduler
from utils.trainer_cls import PureCleanModelTrainer
from utils.aggregate_block.fix_random import fix_random
from utils.per_input_scores import save_per_input_scores
from scipy.stats import rankdata
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.log_assist import get_git_info
from utils.aggregate_block.dataset_and_transform_generate import dataset_and_transform_generate, get_input_shape, get_num_classes, get_transform
from utils.save_load_attack import load_attack_result, save_defense_result
from sklearn.metrics import confusion_matrix
from sklearn import metrics
from utils.bd_dataset_v2 import dataset_wrapper_with_transform, xy_iter, prepro_cls_DatasetBD_v2
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

def get_features(name, model, dataloader, target_layer):
    with torch.no_grad():
        model.eval()
        TOO_SMALL_ACTIVATIONS = 32
    activations_all = []
    for i, (x_batch, y_batch) in enumerate(dataloader):
        assert name in ['preactresnet18', 'vgg19','vgg19_bn', 'resnet18', 'mobilenet_v3_large', 'densenet161', 'efficientnet_b3','convnext_tiny','vit_b_16', 'resnet18_xai', 'resnet18_xai_celeba'], f"Unsupported model name: {name}"
        x_batch = x_batch.to(args.device)
        if name == 'preactresnet18':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'vgg19':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'vgg19_bn':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'resnet18' or name == 'resnet18_xai' or name == 'resnet18_xai_celeba':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'mobilenet_v3_large':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'densenet161':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            outs[0] = torch.nn.functional.relu(outs[0])
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'efficientnet_b3':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'convnext_tiny':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                outs.append(out.data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = outs[0].view(outs[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()
        elif name == 'vit_b_16':
            inps,outs = [],[]
            def layer_hook(module, inp, out):
                inps.append(inp[0].data)
            hook = target_layer.register_forward_hook(layer_hook)
            _ = model(x_batch)
            activations = inps[0].view(inps[0].size(0), -1)
            activations_all.append(activations.cpu())
            hook.remove()

    activations_all = torch.cat(activations_all, axis=0)
    return activations_all


class spectral(defense):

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

        self.args = args

        if getattr(args, 'checkpoint_path', None) is not None:
            self.set_paths(
                checkpoint_path=getattr(args, 'checkpoint_path', None),
                poisoned_data_path=getattr(args, 'poisoned_data_path', None),
                save_root=getattr(args, 'save_root', None),
                attack_name=getattr(args, 'attack_name', None),
                dataset_json=getattr(args, 'dataset_json', None),
                xai_target_class=getattr(args, 'xai_target_class', None),
            )
        elif 'result_file' in args.__dict__ :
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
        parser.add_argument('--yaml_path', type=str, default="./config/detection/spectral/cifar10.yaml", help='the path of yaml')

        #set the parameter for the spectral defense
        parser.add_argument('--percentile', type=float)
        parser.add_argument('--target_layer', type=str, default='layer4', help='named module to hook for activations, e.g. layer4 for resnet')
        parser.add_argument('--clean_sample_num', type=int)

        parser.add_argument('--checkpoint_path', type=str, help='path to the model checkpoint or attack_result.pt')
        parser.add_argument('--poisoned_data_path', type=str, help='path to the poisoned test images (XAI_poisoning bd_test_dataset ImageFolder); required for the fair-comparison test-pool mode')
        parser.add_argument('--save_root', type=str, help='root directory where detection results are saved')
        parser.add_argument('--attack_name', type=str, help='attack folder name used under save_root/dataset/')
        parser.add_argument('--dataset_json', type=str, help='path to an XAI_poisoning dataset.json. Spectral normally inspects the real training set, which XAI_poisoning never touches, so when this is given (together with poisoned_data_path) Spectral instead runs over the same small clean+poisoned test-split pool (test_set/poisoned_test_set) that XAI_poisoning itself uses, for a fair comparison')
        parser.add_argument('--xai_target_class', type=int, help='attack target class used to relabel poisoned pool samples for the all2one fair-comparison mode; auto-derived from the XAI_poisoning config.yaml next to dataset_json if not given')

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

    def _derive_xai_config_path(self, dataset_json_path: str) -> Optional[str]:
        parts = os.path.normpath(dataset_json_path).split(os.sep)
        if 'datasets' not in parts:
            return None
        idx = parts.index('datasets')
        candidate = os.sep.join(parts[:idx] + ['configs'] + parts[idx + 1:-1] + ['config.yaml'])
        return candidate if os.path.isfile(candidate) else None

    def _load_xai_target_class(self, dataset_json_path: str) -> int:
        config_path = self._derive_xai_config_path(dataset_json_path)
        if config_path is None:
            raise FileNotFoundError(
                f'Could not find the XAI_poisoning config.yaml next to {dataset_json_path}; '
                'pass --xai_target_class explicitly.'
            )
        with open(config_path, 'r', encoding='utf-8') as f:
            xai_config = yaml.safe_load(f)
        poisoned_cfg = xai_config['datasets']['poisoned']
        strategy = poisoned_cfg.get('poisoning_strategy')
        if strategy != 'all2one':
            raise ValueError(
                f"Unsupported poisoning_strategy '{strategy}' in {config_path}: "
                "the fair-comparison test-pool mode only supports all2one attacks."
            )
        return int(poisoned_cfg['target_class'])

    @staticmethod
    def _flatten_index_dict(index_dict: Dict[str, List[int]]) -> List[int]:
        flat = []
        for indices in index_dict.values():
            flat.extend(int(i) for i in indices)
        return sorted(flat)

    def _load_bundle_as_attack_result(self, bundle_path: str):
        '''
        Reconstruct clean_train/clean_test/bd_train/bd_test from a foreign attack_result.pt
        bundle, the same way utils.save_load_attack.load_attack_result does, but using this
        repo's own local dataset_path instead of requiring 'record' in the bundle's path.
        '''
        load_file = torch.load(bundle_path, map_location='cpu')

        required_keys = ['model_name', 'num_classes', 'model', 'data_path', 'img_size', 'clean_data', 'bd_train', 'bd_test']
        if not all(key in load_file for key in required_keys):
            return load_file

        clean_setting = type('Args', (), {})()
        clean_setting.dataset = load_file['clean_data']
        clean_setting.dataset_path = self.args.dataset_path
        clean_setting.img_size = load_file['img_size']

        train_dataset_without_transform, train_img_transform, train_label_transform, \
            test_dataset_without_transform, test_img_transform, test_label_transform = dataset_and_transform_generate(clean_setting)

        clean_train_dataset_with_transform = dataset_wrapper_with_transform(
            train_dataset_without_transform, train_img_transform, train_label_transform,
        )
        clean_test_dataset_with_transform = dataset_wrapper_with_transform(
            test_dataset_without_transform, test_img_transform, test_label_transform,
        )

        if load_file['bd_train'] is not None:
            bd_train_dataset = prepro_cls_DatasetBD_v2(train_dataset_without_transform)
            bd_train_dataset.set_state(load_file['bd_train'])
            bd_train_dataset_with_transform = dataset_wrapper_with_transform(
                bd_train_dataset, train_img_transform, train_label_transform,
            )
        else:
            bd_train_dataset_with_transform = None

        bd_test_dataset = prepro_cls_DatasetBD_v2(test_dataset_without_transform)
        bd_test_dataset.set_state(load_file['bd_test'])
        bd_test_dataset_with_transform = dataset_wrapper_with_transform(
            bd_test_dataset, test_img_transform, test_label_transform,
        )

        new_dict = copy.deepcopy(load_file['model'])
        for k, v in load_file['model'].items():
            if k.startswith('module.'):
                del new_dict[k]
                new_dict[k[7:]] = v
        load_file['model'] = new_dict

        model = generate_cls_model(load_file['model_name'], load_file['num_classes'])
        old_keys = list(load_file['model'].keys())
        assert len(old_keys) == len(model.state_dict().keys()), "state_dict key length not match"
        for key_idx, model_key in enumerate(model.state_dict().keys()):
            if model_key != old_keys[key_idx]:
                load_file['model'][model_key] = load_file['model'].pop(old_keys[key_idx])

        return {
            'model_name': load_file['model_name'],
            'model': load_file['model'],
            'clean_train': clean_train_dataset_with_transform,
            'clean_test': clean_test_dataset_with_transform,
            'bd_train': bd_train_dataset_with_transform,
            'bd_test': bd_test_dataset_with_transform,
        }

    def set_paths(self, checkpoint_path, poisoned_data_path, save_root, attack_name=None, dataset_json=None, xai_target_class=None):
        if checkpoint_path is None:
            raise ValueError('checkpoint_path is required when using path-based mode')
        if save_root is None:
            raise ValueError('save_root is required when using path-based mode')

        attack_name = attack_name or self._infer_attack_name(poisoned_data_path or checkpoint_path)
        self.args.attack_name = attack_name
        self.args.checkpoint_path = checkpoint_path
        self.args.poisoned_data_path = poisoned_data_path
        self.args.save_root = save_root

        if dataset_json is None and poisoned_data_path is not None:
            dataset_json = self._derive_dataset_json_path(poisoned_data_path)
        elif dataset_json is not None and not os.path.isfile(dataset_json):
            raise FileNotFoundError(f'dataset_json not found: {dataset_json}')
        self.args.dataset_json = dataset_json

        save_path = os.path.join(save_root, self.args.dataset, attack_name, 'spectral_pretrain')
        os.makedirs(save_path, exist_ok=True)

        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = os.path.join(save_path, 'detection_info')
            os.makedirs(self.args.checkpoint_save, exist_ok=True)

        if self.args.log is None:
            self.args.log = os.path.join(save_path, 'log')
            os.makedirs(self.args.log, exist_ok=True)

        if dataset_json is not None and poisoned_data_path is not None:
            ### fair-comparison mode: run over the same clean+poisoned test-split pool as XAI_poisoning
            self.args.xai_target_class = xai_target_class if xai_target_class is not None else self._load_xai_target_class(dataset_json)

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
                'model': self._load_state_dict(checkpoint_path),
                'bd_test_folder': ImageFolder(poisoned_data_path),
                'clean_test': clean_test_dataset,
                'mode': 'xai_test_pool',
            }
        else:
            ### legacy mode: reconstruct the real (full) training set from the foreign bundle
            bundle_path = self._resolve_bundle_path(checkpoint_path)
            self.result = self._load_bundle_as_attack_result(bundle_path)
            self.result['mode'] = 'full_bd_train'

    def set_result(self, result_file):
        attack_file = 'record/' + result_file
        save_path = 'record/' + result_file + '/detection/spectral_pretrain/'
        if not (os.path.exists(save_path)):
            os.makedirs(save_path)
        # assert(os.path.exists(save_path))    
        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = save_path + 'checkpoint/'
            if not (os.path.exists(self.args.checkpoint_save)):
                os.makedirs(self.args.checkpoint_save) 
        if self.args.log is None:
            self.args.log = save_path + 'log/'
            if not (os.path.exists(self.args.log)):
                os.makedirs(self.args.log)  
        self.result = load_attack_result(attack_file + '/attack_result.pt')

    def set_trainer(self, model):
        self.trainer = PureCleanModelTrainer(
            model,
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

    def cal(self, true, pred):
        TN, FP, FN, TP = confusion_matrix(true, pred).ravel()
        return TN, FP, FN, TP 
    def metrix(self,TN, FP, FN, TP):
        TPR = TP/(TP+FN) if (TP+FN) != 0 else 0
        FPR = FP/(FP+TN) if (FP+TN) != 0 else 0
        precision = TP/(TP+FP) if (TP+FP) != 0 else 0
        acc = (TP+TN)/(TN+FP+FN+TP) if (TN+FP+FN+TP) != 0 else 0
        return TPR, FPR, precision, acc

    def filtering(self):
        start = time.perf_counter()
        self.set_devices()
        fix_random(self.args.random_seed)

        ### a. prepare the model and dataset
        model = generate_cls_model(self.args.model,self.args.num_classes)
        model.load_state_dict(self.result['model'])
        if "," in self.device:
            model = torch.nn.DataParallel(
                model,
                device_ids=[int(i) for i in self.args.device[5:].split(",")]  # eg. "cuda:2,3,7" -> [2,3,7]
            )
            self.args.device = f'cuda:{model.device_ids[0]}'
            model.to(self.args.device)
        else:
            model.to(self.args.device)

        module_dict = dict(model.named_modules())
        target_layer = module_dict[args.target_layer]

        dataset_json_path = getattr(self.args, 'dataset_json', None)
        pool_mode = self.result.get('mode', 'full_bd_train')

        if pool_mode == 'xai_test_pool':
            ### fair-comparison mode: same clean+poisoned test-split pool XAI_poisoning itself uses,
            ### since Spectral normally inspects the real training set, which XAI_poisoning never touches
            with open(dataset_json_path, 'r', encoding='utf-8') as f:
                xai_dataset_json = json.load(f)
            xai_clean_indices = self._flatten_index_dict(xai_dataset_json['test_set'])
            xai_poisoned_indices = self._flatten_index_dict(xai_dataset_json['poisoned_test_set'])
            target_class = self.args.xai_target_class

            clean_test_dataset = self.result['clean_test'].wrapped_dataset
            images = []
            labels = []
            for img, label in clean_test_dataset:
                images.append(img)
                labels.append(label)

            bd_test_folder = self.result['bd_test_folder']

            images_poison = [images[i] for i in xai_clean_indices]
            labels_poison = [labels[i] for i in xai_clean_indices]
            n_clean = len(images_poison)
            for i in xai_poisoned_indices:
                img, _orig_label = bd_test_folder[i]
                images_poison.append(img)
                labels_poison.append(target_class)

            pindex = np.arange(n_clean, len(images_poison))
        else:
            # Setting up the data and the model
            train_tran = get_transform(self.args.dataset, *([self.args.input_height,self.args.input_width]) , train = False)
            train_dataset = self.result['bd_train'].wrapped_dataset
            data_set_without_tran = train_dataset
            data_set_o = self.result['bd_train']
            data_set_o.wrapped_dataset = data_set_without_tran
            data_set_o.wrap_img_transform = train_tran
            data_set_o.wrapped_dataset.getitem_all = False
            pindex = np.where(np.array(data_set_o.poison_indicator) == 1)[0]
            dataset = data_set_o

            images_poison = []
            labels_poison = []
            for img, label in dataset.wrapped_dataset:
                images_poison.append(img)
                labels_poison.append(label)

            # initialize data augmentation
            logging.info(f'Dataset Size: {len(dataset)}' )

        if 'target_label' in args.__dict__:
            if isinstance(self.args.target_label,(int)):
                poison_labels = [self.args.target_label]
            else:
                poison_labels = self.args.target_label
        else:
            poison_labels = range(self.args.num_classes)

        test_tran = get_transform(self.args.dataset, *([self.args.input_height,self.args.input_width]) , train = False)
        bd_train_dataset = xy_iter(images_poison, labels_poison,transform=test_tran)
        bd_train_dataloader = DataLoader(bd_train_dataset,batch_size=self.args.batch_size, shuffle=False)

        feats = get_features(args.model, model, bd_train_dataloader, target_layer)


        re_all = []
        raw_scores = np.full(len(labels_poison), np.nan)
        class_rank = np.zeros(len(labels_poison))
        for target_label in poison_labels:
            lbl = target_label
            cur_indices = [i for i,v in enumerate(labels_poison) if v==lbl]
            
            ### b. get the activation as representation for each data
            full_cov = [feats[temp_idx].cpu().numpy() for temp_idx in cur_indices]
            full_cov = np.array(full_cov)
            
            ### c. detect the backdoor data by the SVD decomposition
            total_p = self.args.percentile            
            full_mean = np.mean(full_cov, axis=0, keepdims=True)            
        
            centered_cov = full_cov - full_mean
            u,s,v = np.linalg.svd(centered_cov, full_matrices=False)
            logging.info(f'Top 7 Singular Values: {s[0:7]}')
            eigs = v[0:1]  
            p = total_p
            corrs = np.matmul(eigs, np.transpose(full_cov)) #shape num_top, num_active_indices
            scores = np.linalg.norm(corrs, axis=0) #shape num_active_indices
            raw_scores[cur_indices] = scores
            # within-class rank in [0, 1]; a class with a single input gets the neutral rank 0.5
            class_rank[cur_indices] = (rankdata(scores, method='average') - 1) / (len(scores) - 1) if len(scores) > 1 else 0.5
            logging.info(f'Length Scores: {len(scores)}' )
            p_score = np.percentile(scores, p)
            top_scores = np.where(scores>p_score)[0]
            logging.info(f'{top_scores}')
            

            removed_inds = np.copy(top_scores)
            re = [cur_indices[v] for i,v in enumerate(removed_inds)]
            re_all.extend(re)
            
        suspect_index = re_all

        pool_size = len(images_poison)
        true_index = np.zeros(pool_size)
        for i in range(len(true_index)):
            if i in pindex:
                true_index[i] = 1

        record_id = getattr(self.args, 'attack_name', None) or getattr(self.args, 'result_file', None) or 'unknown'

        findex = np.zeros(pool_size)
        for i in range(len(findex)):
            if i in suspect_index:
                findex[i] = 1
        tn, fp, fn, tp = self.cal(true_index, findex)
        unscored = ~np.isfinite(raw_scores)
        raw_scores[unscored] = np.nanmin(raw_scores) if (~unscored).any() else 0.0
        save_per_input_scores(
            self.args.save_path, label=true_index, score=class_rank, flagged=findex,
            score_definition='Spectral within-class percentile rank (0..1) of the top-singular-vector outlier score '
                             '(flagged iff raw score > class percentile p)',
            raw_score=raw_scores, unscored=unscored.astype(np.int8),
        )
        TPR, FPR, precision, acc = self.metrix(tn, fp, fn, tp)
        f1 = 2 * (precision * TPR) / (precision + TPR) if precision + TPR != 0 else 0

        new_TP = tp
        new_FN = fn*9
        new_FP = fp*1
        precision = new_TP / (new_TP + new_FP) if new_TP + new_FP != 0 else 0
        recall = new_TP / (new_TP + new_FN) if new_TP + new_FN != 0 else 0
        fw1 = 2*(precision * recall)/ (precision + recall) if precision + recall != 0 else 0
        end = time.perf_counter()
        time_miniute = (end-start)/60

        summary = {
            'dataset': self.args.dataset,
            'attack_name': record_id,
            'record': getattr(self.args, 'result_file', None),
            'checkpoint_path': getattr(self.args, 'checkpoint_path', None),
            'poisoned_data_path': getattr(self.args, 'poisoned_data_path', None),
            'dataset_json': dataset_json_path,
            'used_fixed_sample_indices': dataset_json_path is not None,
            'pool_mode': pool_mode,
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp),
            'TPR': float(TPR),
            'FPR': float(FPR),
            'precision': float(precision),
            'acc': float(acc),
            'recall': float(recall),
            'weight_f_score': float(fw1),
            'f1': float(f1),
            'percentile': float(self.args.percentile),
            'suspected_count': int(len(suspect_index)),
            'pool_size': int(pool_size),
            'elapsed_seconds': float(end - start),
            'elapsed_minutes': float(time_miniute),
        }

        summary_path = os.path.join(self.args.save_path, 'detection_result.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        

    def detection(self,result_file):
        self.set_result(result_file)
        self.set_logger()
        result = self.filtering()
        return result

    def detection_from_paths(self, checkpoint_path, poisoned_data_path, save_root, attack_name=None, dataset_json=None, xai_target_class=None):
        self.set_paths(checkpoint_path, poisoned_data_path, save_root, attack_name=attack_name, dataset_json=dataset_json, xai_target_class=xai_target_class)
        self.set_logger()
        result = self.filtering()
        return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=sys.argv[0])
    spectral.add_arguments(parser)
    args = parser.parse_args()
    spectral_method = spectral(args)
    if args.checkpoint_path is not None:
        result = spectral_method.detection_from_paths(
            args.checkpoint_path,
            args.poisoned_data_path,
            args.save_root,
            attack_name=args.attack_name,
            dataset_json=args.dataset_json,
            xai_target_class=args.xai_target_class,
        )
    else:
        if "result_file" not in args.__dict__:
            args.result_file = 'defense_test_badnet'
        elif args.result_file is None:
            args.result_file = 'defense_test_badnet'
        result = spectral_method.detection(args.result_file)
