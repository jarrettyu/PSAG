# PSAG: Projection-based Stabilized Attribution Guidance for Online Continual Learning

Official implementation of "PSAG: Projection-based Stabilized Attribution Guidance for Online Continual Learning"

## Highlights
  
- PSAG leverages explainable AI attributions to guide representation learning at multiple levels, addressing both catastrophic forgetting and insufficient training.
- Feature-level contrastive guidance, loss-level importance weighting, and metric-level manifold projection work together to stabilize online continual learning.
- Maintains consistent knowledge through exponential moving average updates, preventing feedback loops during attribution computation.

## Datasets

### Online Class Incremental
- Split CIFAR-10
- Split CIFAR-100
- Split Mini-ImageNet

### Data Preparation
- CIFAR-10 & CIFAR-100 will be downloaded automatically during the first run
- Mini-ImageNet: Download from https://www.kaggle.com/whitemoon/miniimagenet/download, and place it in `datasets/mini_imagenet/`

## Requirements

See [requirements.txt](requirements.txt) for detailed dependencies. Main requirements:
- Python 3.7+
- PyTorch 1.7+
- torchvision
- captum (for attribution methods)
- numpy, matplotlib, scipy, scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Example Commands on Split CIFAR-10

#### ER 
```bash
python general_main.py \
    --num_runs 5 --data cifar10 --cl_type nc --log_name "er" \
    --agent ER --retrieve random --update random \
    --mem_size 500 --eps_mem_batch 64 --num_task 5 --num_classes 10
```

#### ER-LAS
```bash
python general_main.py \
    --num_runs 5 --data cifar10 --cl_type nc --log_name "er_las" \
    --agent ER --retrieve random --update random \
    --mem_size 500 --eps_mem_batch 10 --num_task 5 --num_classes 10 \
    --if_las True --tau 1.0 --window_length 1000
```

#### SSCR
```bash
python general_main.py \
    --num_runs 5 --data cifar10 --cl_type nc --log_name "sscr" \
    --agent SSCR --retrieve random --update summarize \
    --mem_size 500 --eps_mem_batch 64 --num_task 5 --num_classes 10 \
    --images_per_class 10 --head mlp --temp 0.07 \
    --lr_img 4e-3 --summarize_interval 6 --queue_size 64 --mem_weight 1
```

#### PSAG
```bash
python general_main.py \
    --num_runs 5 --data cifar10 --cl_type nc --log_name "psag" \
    --agent XAI_Contrastive --retrieve random --update summarize \
    --mem_size 500 --eps_mem_batch 64 --num_task 5 --num_classes 10 \
    --images_per_class 10 --head mlp --temp 0.07 \
    --lr_img 4e-3 --summarize_interval 6 --queue_size 64 --mem_weight 1 \
    --xai_weight 2.0 --use_manifold False --enable_loss_weighting False --loss_weight_alpha 0.1 \
    --attr_type gradient --init_update_rate 0.1 --later_update_rate 0.001 --update_freq 50
```

Detailed descriptions of all options can be found in [general_main.py](general_main.py)

## Acknowledgement

This project is mainly based on [online-continual-learning](https://github.com/RaptorMai/online-continual-learning) and [SSD](https://github.com/vimar-gu/SSD)