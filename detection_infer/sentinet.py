'''
Sentinet: Detecting localized universal attacks against deep learning systems
This file is modified based on the following source:
link : https://github.com/wanlunsec/Beatrix/blob/master/defenses/SentiNet/SentiNet.py

@inproceedings{chou2020sentinet,
  title={Sentinet: Detecting localized universal attacks against deep learning systems},
  author={Chou, Edward and Tramer, Florian and Pellegrino, Giancarlo},
  booktitle={2020 IEEE Security and Privacy Workshops (SPW)},
  pages={48--54},
  year={2020},
  organization={IEEE}
}

This file implements the (detection) defense method called SentiNet.

basic sturcture for defense method:
    1. basic setting: args
    2. attack result(model, train data, test data)
    3. SentiNet detection:
        a. obtain the masks of detected samples by GradCAM.
        b. add the corresponding content in clean samples to the detected samples, and obtain the fooled rate and average confidence.
        c. detect the samples whose average confidence exceeds the threshold as poisoned.
    4. Record TPR and FPR, where the detected samples consist of 1000 clean samples and 9000 poisoned samples.
'''


import argparse
import json
from math import e
import os,sys
import numpy as np
import torch
import torch.nn as nn
sys.path.append('../')
sys.path.append(os.getcwd())
import torch.nn.functional as F
from torchvision import transforms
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
from utils.save_load_attack import load_attack_result, save_defense_result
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
from pytorch_grad_cam import (
    GradCAM,
    ScoreCAM,
    GradCAMPlusPlus,
    AblationCAM,
    XGradCAM,
    EigenCAM,
    FullGrad,
)

class ToNumpy:
    def __call__(self, x):
        x = np.array(x)
        if len(x.shape) == 2:
            x = np.expand_dims(x, axis=2)
        return x


class Normalize:
    def __init__(self, args, expected_values, variance):
        self.n_channels = args.input_channel
        self.expected_values = expected_values
        self.variance = variance
        assert self.n_channels == len(self.expected_values)

    def __call__(self, x):
        x_clone = x.clone()
        for channel in range(self.n_channels):
            x_clone[:, :, channel] = (x[:, :, channel] - self.expected_values[channel]) / self.variance[channel]
        return x_clone


class Denormalize:
    def __init__(self, args, expected_values, variance):
        self.n_channels = args.input_channel
        self.expected_values = expected_values
        self.variance = variance
        assert self.n_channels == len(self.expected_values)

    def __call__(self, x):
        x_clone = x.clone()
        for channel in range(self.n_channels):
            x_clone[:, :, channel] = x[:, :, channel] * self.variance[channel] + self.expected_values[channel]
        return x_clone

class SentiNet:
    def __init__(self, args):
        super().__init__()
        self.normalizer = self._get_normalize(args)
        self.denormalizer = self._get_denormalize(args)
        self.device = args.device
        self.input_height,self.input_width,self.input_channel = args.input_height,args.input_width,args.input_channel

    def _get_denormalize(self, args):
        if args.dataset == "cifar10":
            denormalizer = Denormalize(args, [0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261])
        elif args.dataset == "mnist":
            denormalizer = Denormalize(args, [0.5], [0.5])
        elif args.dataset == "gtsrb":
            denormalizer = None
        elif args.dataset == "cifar100":
            denormalizer = Denormalize(args, [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        elif args.dataset == "svhn":
            denormalizer = Denormalize(args, [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970])
        elif args.dataset == "celeba":
            denormalizer = None
        else:
            raise Exception("Invalid dataset")
        return denormalizer

    def _get_normalize(self, args):
        if args.dataset == "cifar10":
            normalizer = Normalize(args, [0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261])
        elif args.dataset == "mnist":
            normalizer = Normalize(args, [0.5], [0.5])
        elif args.dataset == "gtsrb":
            normalizer = None
        elif args.dataset == "cifar100":
            normalizer = Normalize(args, [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        elif args.dataset == "svhn":
            normalizer = Normalize(args, [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970])
        elif args.dataset == "celeba":
            normalizer = None
        else:
            raise Exception("Invalid dataset")
        if normalizer:
            transform = transforms.Compose([transforms.ToTensor(), normalizer])
        else:
            transform = transforms.ToTensor()
        return transform

    def normalize(self, x):
        if self.normalizer:
            x = self.normalizer(x)
        return x

    def denormalize(self, x):
        if self.denormalizer:
            x = self.denormalizer(x)
        return x

    def _superimpose(self, background, overlay, mask):
        output = background*mask + overlay*(1.0 - mask)
        output = np.clip(output, 0, 255).astype(np.uint8)
        assert len(output.shape) == 3
        return output

    def _get_entropy(self, background, mask, dataset, classifier, target_label):
        index_overlay = np.arange(len(dataset))
        inert_pattern = np.random.rand(len(dataset),self.input_height,self.input_width,self.input_channel) * 255.0
        inert_pattern = np.clip(inert_pattern, 0, 255).astype(np.uint8)
        x1_add = [0] * len(dataset)
        x2_add = [0] * len(dataset)
        for index in range(len(dataset)):
            add_image = self._superimpose(background, np.array(dataset[index_overlay[index]][0]), mask)
            add_image = self.normalize(add_image)
            x1_add[index] = add_image
            ip_image = self._superimpose(background, inert_pattern[index], mask)
            ip_image = self.normalize(ip_image)
            x2_add[index] = ip_image
        with torch.no_grad():
            py1_add = classifier(torch.stack(x1_add).to(self.device))
            py2_add = classifier(torch.stack(x2_add).to(self.device))
            py2_add = F.softmax(py2_add, dim=1)
        _, yR = torch.max(py1_add, 1)
        conf_ip, _ = torch.max(py2_add, 1)
        fooled_y = torch.sum(torch.where(yR==target_label,1.0,0.0))/len(dataset)
        avg_conf_ip = torch.mean(conf_ip)
        return fooled_y.detach().cpu().numpy(), avg_conf_ip.detach().cpu().numpy()

    def __call__(self, background, mask, dataset, classifier, target_label):
        return self._get_entropy(background, mask, dataset, classifier, target_label)



class sentinet(defense):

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

        if getattr(args, 'checkpoint_path', None) is not None or getattr(args, 'poisoned_data_path', None) is not None:
            self.set_paths(
                checkpoint_path=getattr(args, 'checkpoint_path', None),
                poisoned_data_path=getattr(args, 'poisoned_data_path', None),
                save_root=getattr(args, 'save_root', None),
                attack_name=getattr(args, 'attack_name', None),
                dataset_json=getattr(args, 'dataset_json', None),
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
        parser.add_argument('--yaml_path', type=str, default="./config/detection/sentinet/cifar10.yaml", help='the path of yaml')
        parser.add_argument('--clean_sample_num', type=int)
        parser.add_argument('--target_layer', type=str, default='layer4.1.conv2') ## the layer to be visualized in gradcam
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

        save_path = os.path.join(save_root, self.args.dataset, attack_name, 'sentinet_infer')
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

    def detection_from_paths(self, checkpoint_path, poisoned_data_path, save_root, attack_name=None, dataset_json=None):
        self.set_paths(checkpoint_path, poisoned_data_path, save_root, attack_name=attack_name, dataset_json=dataset_json)
        self.set_logger()
        result = self.filtering()
        return result

    def set_result(self, result_file):
        attack_file = 'record/' + result_file
        save_path = 'record/' + result_file + '/detection/sentinet_infer/'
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
        ### SentiNet superimposes raw images directly (not through test_tran), so they must already
        ### be resized to the model's input resolution - otherwise they won't broadcast against the
        ### (input_height, input_width) GradCAM mask when the dataset's native size differs (e.g. celeba)
        resize_tran = transforms.Resize((self.args.input_height, self.args.input_width))
        bd_test_dataset = self.result['bd_test'].wrapped_dataset
        if hasattr(bd_test_dataset, 'poison_indicator'):
            pindex = np.where(np.array(bd_test_dataset.poison_indicator) == 1)[0]
        else:
            pindex = np.arange(len(bd_test_dataset))

        module_dict = dict(model.named_modules())
        target_layer = module_dict[args.target_layer]
        sentinet_detector = SentiNet(self.args)
        cam = GradCAM(model=model, target_layers=[target_layer], use_cuda=args.device)
        clean_test_dataset = self.result['clean_test'].wrapped_dataset

        ### b. find a clean sample from test dataset
        images = []
        labels = []
        for img, label in clean_test_dataset:
            images.append(resize_tran(img))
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

        clean_dataset = [(image_c[i], label_c[i]) for i in range(len(image_c))]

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

        ### c. load test dataset with poison samples
        images_poison = []
        labels_poison = []
        if xai_poisoned_indices is not None:
            for i in xai_poisoned_indices:
                img, label, *other_info = bd_test_dataset[i]
                images_poison.append(resize_tran(img))
                labels_poison.append(label)
        else:
            for img, label,*other_info in bd_test_dataset:
                images_poison.append(resize_tran(img))
                labels_poison.append(label)

        ### d. combine poisoned samples with clean samples
        if xai_clean_indices is not None:
            images_clean = [images[i] for i in xai_clean_indices]
            labels_clean = [labels[i] for i in xai_clean_indices]
        else:
            random_clean_index = np.random.choice(np.arange(len(images)), 1000, replace=False)
            images_clean = [images[i] for i in random_clean_index]
            labels_clean = [labels[i] for i in random_clean_index]
        detected_samples = images_poison + images_clean
        detected_labels = labels_poison + labels_clean

        test_dataset = xy_iter(detected_samples, detected_labels, transform=test_tran)
        test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

        target_category = None
        grayscale_cams = []
        for input, label in test_dataloader:
            graycams = cam(input_tensor=input, targets=target_category)
            grayscale_cams.append(graycams)
        grayscale_cams = np.concatenate(grayscale_cams,axis=0)

        masks = np.where(grayscale_cams >= args.mask_cond,1,0)
        masks = np.expand_dims(masks,axis=-1)
        sentinet_labels = []
        with torch.no_grad():
            for input, label in test_dataloader:
                input = input.to(self.args.device)
                preds = model(input)
                _, pred_labels = torch.max(preds, 1)
                sentinet_labels.append(pred_labels.detach().cpu().numpy())
        sentinet_labels = np.concatenate(sentinet_labels,axis=0)


        list_fooled = []
        list_avgconf = []
        for index in range(len(detected_samples)):
            background = np.array(detected_samples[index])
            mask = masks[index]
            label = sentinet_labels[index]
            fooled, avgconf = sentinet_detector(background, mask, clean_dataset, model, label)
            list_fooled.append(fooled)
            list_avgconf.append(avgconf)

        suspect_index = np.where(np.array(list_avgconf)>0.9)[0]

        true_index = np.zeros(len(detected_samples))
        for i in range(len(true_index)):
            if i < len(labels_poison):
                true_index[i] = 1

        record_id = getattr(self.args, 'attack_name', None) or getattr(self.args, 'result_file', None) or 'unknown'

        findex = np.zeros(len(detected_samples))
        for i in range(len(findex)):
            if i in suspect_index:
                findex[i] = 1

        tn, fp, fn, tp = self.cal(true_index, findex)
        save_per_input_scores(
            self.args.save_path, label=true_index, score=np.array(list_avgconf, dtype=np.float64), flagged=findex,
            score_definition='SentiNet average confidence on clean images with the GradCAM region pasted in (flagged iff > 0.9)',
            fooled=np.array(list_fooled, dtype=np.float64),
        )
        TPR, FPR, precision, acc = self.metrix(tn, fp, fn, tp)
        recall = tp / (tp + fn) if tp + fn != 0 else 0
        fw1 = 2 * (precision * recall) / (precision + recall) if precision + recall != 0 else 0
        end = time.perf_counter()
        time_miniute = (end - start) / 60

        summary = {
            'dataset': self.args.dataset,
            'attack_name': record_id,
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
            'clean_sample_num': int(self.args.clean_sample_num),
            'mask_cond': float(self.args.mask_cond),
            'target_layer': self.args.target_layer,
            'suspected_count': int(len(suspect_index)),
            'poisoned_count': int(len(images_poison)),
            'clean_detect_count': int(len(images_clean)),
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=sys.argv[0])
    sentinet.add_arguments(parser)
    args = parser.parse_args()
    sentinet_method = sentinet(args)
    if args.checkpoint_path is not None or args.poisoned_data_path is not None:
        result = sentinet_method.detection_from_paths(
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
        result = sentinet_method.detection(args.result_file)