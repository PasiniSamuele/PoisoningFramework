# Attack hyperparameters

Attacks: BadNets, Blended, InputAware, Refool, SIG, SSBA, TrojanNN, WaNet.
Datasets: CIFAR-10, CIFAR-100, GTSRB, SVHN, CelebA.
Values come from `config/attack/<attack>/<dataset>_resnet18.yaml`.

## Common setup

For all attacks and datasets we train ResNet-18 with SGD (momentum 0.9, weight decay 5e-4) and a cosine-annealing
learning-rate schedule. The target class is 0 (all-to-one) and the seed is 1.

- **Learning rate:** 0.01 everywhere, except:
  - BadNets and Blended on GTSRB use 0.005.
  - Blended uses 0.008 on CIFAR-10, CIFAR-100 and SVHN.
  - WaNet on CelebA uses 0.02.
- **Batch size:** 256 everywhere, except CelebA, which uses 64.
- **Poison ratio:** 0.2 everywhere, except:
  - BadNets uses 0.1 on CIFAR-10, CIFAR-100 and GTSRB.
  - SSBA uses 0.1 on GTSRB.
  - InputAware and TrojanNN use 0.1 on CIFAR-100.

## Epochs

The number of epochs depends on both attack and dataset.

- **CIFAR-100:** 80 epochs for every attack (no Refool, SIG or WaNet config exists for this dataset).
- **CIFAR-10:** 15 for BadNets and Blended, 20 for TrojanNN and WaNet, 25 for Refool, SIG and SSBA, 55 for InputAware.
- **GTSRB:** 15 for BadNets, Blended, SSBA and TrojanNN, 10 for Refool, SIG and WaNet, 35 for InputAware.
- **SVHN:** 15 for BadNets and Blended, 25 for Refool, SIG, SSBA, TrojanNN and WaNet, 55 for InputAware.
- **CelebA:** 25 for BadNets, Blended, SIG and TrojanNN, 20 for Refool, 35 for WaNet, 45 for SSBA, 55 for InputAware.

## Exceptions worth knowing

- **InputAware** does not use the `lr` field. It has its own optimizers, with `lr_C = lr_G = lr_M = 0.01`.
  Its `epochs` is the total, including 25 warm-up epochs that only train the mask generator. On CIFAR-10, SVHN and CelebA
  this leaves 30 backdoor epochs, on CIFAR-100 55, and on GTSRB only 10.
- **TrojanNN** first loads a clean pre-trained model (`pretrain_model_path`) to build the trigger, then trains a fresh network
  from scratch. The SVHN config points to the CIFAR-100 clean model, which looks like a copy-paste mistake.
- **Cosine schedule:** `T_max` defaults to 100 and no config overrides it. With 10 to 25 epochs the learning rate therefore
  barely decays (about 95% of the initial value at epoch 15). Only the 80-epoch CIFAR-100 runs decay close to zero.
- **`pretrained: True`** has no effect on `resnet18_xai` and `resnet18_xai_celeba`, which are always trained from scratch.
  It only loads ImageNet weights for the torchvision `resnet18` (Blended and SSBA on CIFAR-100).

## Trigger parameters

| Attack     | Parameters |
|------------|------------|
| BadNets    | Patch image `resource/badnet/trigger_image.png` |
| Blended    | Hello Kitty image, blend alpha 0.2 (train and test) |
| SIG        | `sig_delta` 40, `sig_f` 6 |
| Refool     | `ghost_rate` 0.49, `alpha_t` 0.4, dirty-label (`clean_label: False`) |
| SSBA       | None exposed in the configs |
| TrojanNN   | 2 target neurons in the `linear` layer, target activation 100, 1000 trigger-optimization iterations |
| WaNet      | Warp strength `s` 0.5, grid size `k` 4, `cross_ratio` 2, random rotation 10, random crop 5 |
| InputAware | `mask_density` 0.032, `lambda_div` 1, `lambda_norm` 100, random rotation 10, random crop 5 |
