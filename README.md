# DeFT
This repository is an official implementation of the paper [Decoupled Finetuning for Domain Generalizable Semantic Segmentation](https://openreview.net/forum?id=qZEdmyqCHF) (ICLR'25).

> Abstract: Joint finetuning of a pretrained encoder and a randomly initialized decoder has been the de facto standard in semantic segmentation, but the vulnerability of this approach to domain shift has not been studied. We investigate the vulnerability issue of joint finetuning, and propose a novel finetuning framework called Decoupled FineTuning (DeFT) for domain generalization as a solution. DeFT operates in two stages. Its first stage warms up the decoder with the frozen, pretrained encoder so that the decoder learns task-relevant knowledge while the encoder preserves its generalizable features. In the second stage, it decouples finetuning of the encoder and decoder into two pathways, each of which concatenates an adaptive component (AC) and retentive component (RC); the encoder and decoder play different roles between AC and RC in different pathways. ACs are updated by gradients of the loss on the source domain, while RCs are updated by exponential moving average biased toward their initialization to retain their generalization capability. By the two separate optimization pathways with opposite AC-RC configurations, DeFT reduces the number of learnable parameters virtually, and decreases the distance between learned parameters and their initialization, leading to improved generalization capability. DeFT significantly outperformed existing methods in various domain shift scenarios, and its performance was further boosted by incorporating a simple distance regularization.

Our implementation is heavily derived from [RobustNet](https://github.com/shachoi/RobustNet) (CVPR 2021).

## Installation
The code was tested with PyTorch 2.2.2 (CUDA 12.1).
```bash
conda env create -f environment.yaml   # creates an environment named "dodge"
conda activate dodge
# or: pip install -r requirements.txt
```

## Data preparation
Download the datasets you need (GTAV, Cityscapes, BDD100K, Mapillary Vistas, SYNTHIA) and set their root directories in `config.py`:
```python
__C.DATASET.CITYSCAPES_DIR = '/path/to/Cityscapes'
__C.DATASET.GTAV_DIR = '/path/to/GTAV'
__C.DATASET.BDD_DIR = '/path/to/BDD'
__C.DATASET.MAPILLARY_DIR = '/path/to/Mapillary'
__C.DATASET.SYNTHIA_DIR = '/path/to/SYNTHIA'
```
Train/val/test splits for GTAV and SYNTHIA are provided in `split_data/`.

## Training
Example scripts with a ResNet-50 DeepLabV3+ backbone (`network.deepv3.DeepR50V3PlusD`) are provided in `scripts/`:
```bash
bash scripts/train_res50_gtav.sh   # train on GTAV (4 GPUs)
bash scripts/train_res50_city.sh   # train on Cityscapes (2 GPUs)
```
Decoder warm-up (stage 1) is controlled by `--pre_epoch`, `--lr_pre` and `--weight_decay_pre`; the EMA momentum of the retentive components is set by `--momentum_enc` and `--momentum_dec`.

## Evaluation
Pass the encoder and decoder checkpoints separately:
```bash
torchrun --nproc_per_node=2 valid.py \
    --val_dataset cityscapes bdd100k mapillary \
    --arch network.deepv3.DeepR50V3PlusD \
    --enc_snapshot /path/to/enc_ckpt.pth \
    --dec_snapshot /path/to/dec_ckpt.pth
```
See `scripts/valid_res50.sh` for a complete example.

## Citation
```bibtex
@inproceedings{pahk2025deft,
  title     = {Decoupled Finetuning for Domain Generalizable Semantic Segmentation},
  author    = {Pahk, Jaehyun and Kwon, Donghyeon and Oh, Seong Joon and Kwak, Suha},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025}
}
```

## Original repository
This repository is a copy of [jhpahk/DeFT](https://github.com/jhpahk/DeFT), maintained under the POSTECH CVLab (Prof. Suha Kwak) organization for the AI Guardians project.

