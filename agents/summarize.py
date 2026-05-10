import torch
import numpy as np
from torch.utils import data
from utils.buffer.buffer import Buffer, DynamicBuffer
from agents.base import ContinualLearner
from continuum.data_utils import dataset_transform, BalancedSampler
from utils.setup_elements import transforms_match, input_size_match
from utils.utils import maybe_cuda, AverageMeter, get_attribution_map
from kornia.augmentation import RandomResizedCrop, RandomHorizontalFlip, ColorJitter, RandomGrayscale
import torch.nn as nn
import torch.nn.functional as F
import copy
from torchvision.utils import make_grid, save_image
from utils.attribution_modules import AttributionProjector

from models.resnet import SupConResNet

class SummarizeContrastReplay(ContinualLearner):
    def __init__(self, model, opt, params):
        super(SummarizeContrastReplay, self).__init__(model, opt, params)
        self.buffer = DynamicBuffer(model, params)
        self.mem_size = params.mem_size
        self.eps_mem_batch = params.eps_mem_batch
        self.mem_iters = params.mem_iters
        self.transform = nn.Sequential(
            RandomResizedCrop(size=(input_size_match[self.params.data][1], input_size_match[self.params.data][2]), scale=(0.2, 1.)),
            RandomHorizontalFlip(),
            ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8),
            RandomGrayscale(p=0.2)
        )
        self.queue_size = params.queue_size
        
        # PSAG components initialization
        if params.attr_data_aug or params.attr_feature_aug:
            self.frozen_model = None
            self.attr_projector = None

        # XAI-guided loss weighting general module
        self.enable_loss_weighting = getattr(params, 'enable_loss_weighting', False)
        if self.enable_loss_weighting:
            self.loss_weight_alpha = getattr(params, 'loss_weight_alpha', 1.0)
            # Need frozen model for stable attribution
            if not hasattr(self, 'frozen_model') or self.frozen_model is None:
                self.frozen_model = None  

    def _compute_xai_weighted_loss(self, loss_base, x, y):
        # Compute XAI attribution from frozen model
        with torch.no_grad():
            self.frozen_model.eval()

            # Get attribution map
            baseline_type = getattr(self.params, 'attr_baseline', 'gray')
            attr_type = getattr(self.params, 'attr_type', 'gradient')

            attributions = get_attribution_map(
                self.frozen_model, x, y,
                type=attr_type,
                baseline_type=baseline_type
            )

            # Compute sample importance, sum over all dimensions except batch
            importance = attributions.abs().sum(dim=[1, 2, 3])  # [B]

            # Normalize to [0, 1] per batch
            imp_min = importance.min()
            imp_max = importance.max()
            if imp_max - imp_min > 1e-8:
                importance_norm = (importance - imp_min) / (imp_max - imp_min)
            else:
                importance_norm = torch.ones_like(importance) * 0.5

            # Compute batch weight
            mean_importance = importance_norm.mean()
            batch_weight = 1.0 + self.loss_weight_alpha * (mean_importance - 0.5)

        # Weight the base loss
        weighted_loss = loss_base * batch_weight

        return weighted_loss

    def train_learner(self, x_train, y_train, labels):
        self.before_train(x_train, y_train)
        # set up loader
        train_dataset = dataset_transform(x_train, y_train, transform=transforms_match[self.data])
        train_sampler = BalancedSampler(x_train, y_train, self.batch)
        train_loader = data.DataLoader(train_dataset, batch_size=self.batch, num_workers=0,
                                       drop_last=True, sampler=train_sampler)
        # set up model
        self.model = self.model.train()
        self.buffer.new_condense_task(labels)
        
        # Initialize frozen model and projector if needed
        if self.params.attr_data_aug or self.params.attr_feature_aug or self.enable_loss_weighting:
            if self.frozen_model is None:
                self.frozen_model = copy.deepcopy(self.model)
                for param in self.frozen_model.parameters():
                    param.requires_grad = False
                self.frozen_model.eval()
                if self.enable_loss_weighting:
                    print("[Loss Weighting] Frozen model initialized for SSCR")

            if self.params.attr_feature_aug and self.attr_projector is None:
                with torch.no_grad():
                    # Get input size from training data
                    img_size = x_train.shape[2]
                    dummy_input = torch.randn(1, 3, img_size, img_size)
                    if self.cuda:
                        dummy_input = dummy_input.cuda()
                    dummy_features = self.model.features(dummy_input)
                    feature_dim = dummy_features.shape[1]
                    spatial_dim = img_size * img_size

                self.attr_projector = AttributionProjector(
                    spatial_dim=spatial_dim,
                    channel_dim=feature_dim,
                    proj_type=self.params.proj_type if hasattr(self.params, 'proj_type') else 'adaptive_pool',
                    n_prototypes=self.params.n_prototypes if hasattr(self.params, 'n_prototypes') else 16
                )
                if self.cuda:
                    self.attr_projector = self.attr_projector.cuda()

                proj_lr = self.params.proj_lr if hasattr(self.params, 'proj_lr') else self.params.learning_rate * 0.1
                self.opt.add_param_group({'params': self.attr_projector.parameters(), 'lr': proj_lr})

        # setup tracker
        losses = AverageMeter()
        acc_batch = AverageMeter()

        aff_x = []
        aff_y = []
        
        for ep in range(self.epoch):
            for i, batch_data in enumerate(train_loader):
                # batch update
                batch_x, batch_y = batch_data
                batch_x = maybe_cuda(batch_x, self.cuda)
                batch_y = maybe_cuda(batch_y, self.cuda)
                
                if self.params.attr_type == "integrated":
                    batch_x = batch_x.float()
                
                # Update frozen model using EMA
                if self.params.attr_data_aug or self.params.attr_feature_aug or self.enable_loss_weighting:
                    if i % self.params.update_freq == 0 and i > 0:
                        with torch.no_grad():
                            if self.task_seen == 0:
                                # first phase
                                update_rate = self.params.init_update_rate
                            else:
                                # later phase
                                update_rate = self.params.later_update_rate

                            for current_param, frozen_param in zip(self.model.parameters(), self.frozen_model.parameters()):
                                frozen_param.data.mul_(1 - update_rate).add_(current_param.data, alpha=update_rate)

                for j in range(self.mem_iters):
                    mem_x, mem_y = self.buffer.retrieve(x=batch_x, y=batch_y)

                    if mem_x.size(0) > 0:
                        mem_x = maybe_cuda(mem_x, self.cuda)
                        mem_y = maybe_cuda(mem_y, self.cuda)
                        
                        # Process current batch with PSAG if enabled
                        current_batch_x = batch_x
                        mem_batch_x = mem_x
                        
                        # Current batch attribution augmentation 
                        if self.params.attr_data_aug or self.params.attr_feature_aug:
                            # Get attributions from frozen model
                            self.model.eval()
                            with torch.no_grad():
                                baseline_type = getattr(self.params, 'attr_baseline', 'gray')
                                attributions = get_attribution_map(self.frozen_model, current_batch_x, batch_y, 
                                                                 type=self.params.attr_type, baseline_type=baseline_type)
                            
                                # Compute attribution maps
                                attr_map = torch.sum(torch.abs(attributions), dim=1, keepdim=True)
                                for b in range(attr_map.size(0)):
                                    attr_map[b] = (attr_map[b] - attr_map[b].min()) / (attr_map[b].max() - attr_map[b].min() + 1e-8)
                                
                                # Memory batch attribution augmentation 
                                # Attributions for memory batch
                                mem_attributions = get_attribution_map(self.frozen_model, mem_batch_x, mem_y, 
                                                                     type=self.params.attr_type, baseline_type=baseline_type)
                                mem_attr_map = torch.sum(torch.abs(mem_attributions), dim=1, keepdim=True)
                                for b in range(mem_attr_map.size(0)):
                                    mem_attr_map[b] = (mem_attr_map[b] - mem_attr_map[b].min()) / (mem_attr_map[b].max() - mem_attr_map[b].min() + 1e-8)
                            self.model.train()

                            # soft mask also for feature 
                            soft_mask = torch.sigmoid((attr_map - self.params.data_aug_threshold) * 10)
                            mem_soft_mask = torch.sigmoid((mem_attr_map - self.params.data_aug_threshold) * 10)

                            # Input Enhancement 
                            if self.params.attr_data_aug:
                                if attr_map is not None:
                                    current_batch_x = current_batch_x * (1 + self.params.data_aug_weight * soft_mask)
                                    current_batch_x = torch.clamp(current_batch_x, 0, 1)

                                # Memory input enhancement
                                if mem_attr_map is not None:
                                    mem_batch_x = mem_batch_x * (1 + self.params.data_aug_weight * mem_soft_mask)
                                    mem_batch_x = torch.clamp(mem_batch_x, 0, 1)
                        
                        # Combine memory and current batches
                        combined_batch = torch.cat((mem_batch_x, current_batch_x))
                        combined_labels = torch.cat((mem_y, batch_y))
                        
                        # Apply standard SCR augmentation for contrast 
                        combined_batch_aug = self.transform(combined_batch)
                        
                        # Feature modulation for both original and augmented views
                        if self.params.attr_feature_aug:
                            # Get features
                            features_2d_orig = self.model.features(combined_batch)
                            features_2d_aug = self.model.features(combined_batch_aug)

                            # Combine attribution maps
                            combined_attr_map = torch.cat([mem_attr_map, attr_map], dim=0)

                            # Get modulation weights from projector
                            attr_weights = self.attr_projector(combined_attr_map, features_2d_orig)

                            # Apply modulation with residual
                            enhanced_features_2d_orig = features_2d_orig + self.params.feature_aug_weight * (features_2d_orig * attr_weights)

                            # Project to embeddings
                            emb_orig = self.model.head(enhanced_features_2d_orig)
                            emb_aug = self.model.head(features_2d_aug)

                            # L2 normalization
                            emb_orig_normalized = F.normalize(emb_orig, dim=1)
                            emb_aug_normalized = F.normalize(emb_aug, dim=1)

                            features = torch.cat([emb_orig_normalized.unsqueeze(1), emb_aug_normalized.unsqueeze(1)], dim=1)

                        else:
                            # Standard forward path
                            features = torch.cat([
                                self.model.forward(combined_batch).unsqueeze(1), 
                                self.model.forward(combined_batch_aug).unsqueeze(1)
                            ], dim=1)
                        
                        # Calculate contrastive loss, with optional XAI-guided weighting
                        loss_base = self.criterion(features, combined_labels)
                        if self.enable_loss_weighting:
                            loss = self._compute_xai_weighted_loss(loss_base, combined_batch, combined_labels)
                        else:
                            loss = loss_base
                        losses.update(loss, batch_y.size(0))
                        
                        # Backward and optimize
                        self.opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        self.opt.step()

                # Update memory 
                aff_x.append(batch_x)
                aff_y.append(batch_y)
                if len(aff_x) > self.queue_size:
                    aff_x.pop(0)
                    aff_y.pop(0)
                self.buffer.update(batch_x, batch_y, aff_x=aff_x, aff_y=aff_y, update_index=i, transform=self.transform)

                if i % 100 == 1 and self.verbose:
                    print(
                        '==>>> it: {}, avg. loss: {:.6f}'
                            .format(i, losses.avg())
                    )
                    
        self.after_train()