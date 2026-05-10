import torch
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


class XAI_Contrastive(ContinualLearner):
    def __init__(self, model, opt, params):
        super(XAI_Contrastive, self).__init__(model, opt, params)

        # Use DynamicBuffer if update method is SSCR, else use Buffer
        if params.update == 'summarize':
            self.buffer = DynamicBuffer(model, params)
        else:
            self.buffer = Buffer(model, params)

        self.mem_size = params.mem_size
        self.eps_mem_batch = params.eps_mem_batch
        self.mem_iters = params.mem_iters

        # queue_size needed for DynamicBuffer
        self.queue_size = getattr(params, 'queue_size', 200)  

        # Augmentation for standard contrastive
        self.transform = nn.Sequential(
            RandomResizedCrop(size=(input_size_match[self.params.data][1],
                                   input_size_match[self.params.data][2]),
                            scale=(0.2, 1.)),
            RandomHorizontalFlip(),
            ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8),
            RandomGrayscale(p=0.2)
        )

        # XAI-guided contrastive parameters
        self.xai_weight = getattr(params, 'xai_weight', 1.0)  
        self.use_manifold = getattr(params, 'use_manifold', False)  
        self.enable_loss_weighting = getattr(params, 'enable_loss_weighting', False)  
        self.loss_weight_alpha = getattr(params, 'loss_weight_alpha', 1.0) 
        self.frozen_model = None  

    def train_learner(self, x_train, y_train, labels=None, **kwargs):
        self.before_train(x_train, y_train)

        # Handle both Buffer and DynamicBuffer 
        if self.params.update == 'summarize':
            # DynamicBuffer for SSCR, needs labels
            self.buffer.new_condense_task(labels)
        else:
            # Standard Buffer for SCR, no labels needed
            self.buffer.new_task()

        train_dataset = dataset_transform(x_train, y_train, transform=transforms_match[self.data])
        train_sampler = BalancedSampler(x_train, y_train, self.batch)
        train_loader = data.DataLoader(train_dataset, batch_size=self.batch, num_workers=0,
                                       drop_last=True, sampler=train_sampler)

        self.model = self.model.train()

        # Initialize frozen model for stable attribution
        if self.frozen_model is None:
            self.frozen_model = copy.deepcopy(self.model)
            for param in self.frozen_model.parameters():
                param.requires_grad = False
            self.frozen_model.eval()
            print("[XAI-Contrastive] Frozen model initialized")

        losses = AverageMeter()

        aff_x = []
        aff_y = []

        for ep in range(self.epoch):
            for i, batch_data in enumerate(train_loader):
                batch_x, batch_y = batch_data
                batch_x = maybe_cuda(batch_x, self.cuda)
                batch_y = maybe_cuda(batch_y, self.cuda)

                # Periodically update frozen model, slowly track current model
                if i % self.params.update_freq == 0 and i > 0:
                    with torch.no_grad():
                        update_rate = self.params.init_update_rate if self.task_seen == 0 else self.params.later_update_rate
                        for current_param, frozen_param in zip(self.model.parameters(),
                                                              self.frozen_model.parameters()):
                            frozen_param.data.mul_(1 - update_rate).add_(current_param.data, alpha=update_rate)

                # Memory iterations
                for j in range(self.mem_iters):
                    mem_x, mem_y = self.buffer.retrieve(x=batch_x, y=batch_y)

                    if mem_x.size(0) > 0:
                        mem_x = maybe_cuda(mem_x, self.cuda)
                        mem_y = maybe_cuda(mem_y, self.cuda)

                        # XAI-guided Contrastive 
                        loss = self._xai_contrastive_step(batch_x, batch_y, mem_x, mem_y)

                        losses.update(loss.item(), batch_y.size(0))

                        self.opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        self.opt.step()

                # Update affinity queue for SSCR
                aff_x.append(batch_x)
                aff_y.append(batch_y)
                if len(aff_x) > self.queue_size:
                    aff_x.pop(0)
                    aff_y.pop(0)

                # Update buffer, pass aff_x aff_y for DynamicBuffer, ignored for Buffer
                self.buffer.update(batch_x, batch_y, aff_x=aff_x, aff_y=aff_y,
                                  update_index=i, transform=self.transform)

                if i % 100 == 1 and self.verbose:
                    print(f'==>>> it: {i}, avg. loss: {losses.avg():.6f}')

        self.after_train()

    def _xai_contrastive_step(self, cur_x, cur_y, mem_x, mem_y):
        combined_x = torch.cat([cur_x, mem_x], dim=0)
        combined_y = torch.cat([cur_y, mem_y], dim=0)

        # Augmented version for contrastive
        combined_x_aug = self.transform(combined_x)

        # Compute XAI Attribution, frozen model
        with torch.no_grad():
            self.frozen_model.eval()

            baseline_type = getattr(self.params, 'attr_baseline', 'gray')
            attributions = get_attribution_map(
                self.frozen_model, combined_x, combined_y,
                type=self.params.attr_type,
                baseline_type=baseline_type
            )

            # Attribution map
            attr_importance = attributions.abs().mean(dim=[2, 3]) 

            # Normalize per sample to [0, 1]
            for b in range(attr_importance.size(0)):
                attr_min = attr_importance[b].min()
                attr_max = attr_importance[b].max()
                if attr_max - attr_min > 1e-8:
                    attr_importance[b] = (attr_importance[b] - attr_min) / (attr_max - attr_min)
                else:
                    attr_importance[b] = torch.ones_like(attr_importance[b]) * 0.5

        # Extract Features, current model
        self.model.train()

        # Get 2D features after pooling
        feat_orig = self.model.features(combined_x)  
        feat_aug = self.model.features(combined_x_aug) 

        # Manifold Projection in feature space
        if self.use_manifold:
            feat_orig = F.normalize(feat_orig, p=2, dim=1)
            feat_aug = F.normalize(feat_aug, p=2, dim=1)

        # use mean attribution importance as scalar weight per sample
        feat_weight = attr_importance.mean(dim=1, keepdim=True)  

        # All feature channels get the same weight based on input attribution
        weighted_feat_orig = feat_orig * (1 + self.xai_weight * feat_weight)
        weighted_feat_aug = feat_aug * (1 + self.xai_weight * feat_weight)

        # Pass through projection head
        emb_orig = self.model.head(weighted_feat_orig) 
        emb_aug = self.model.head(weighted_feat_aug)

        # L2 normalize embeddings, standard for contrastive
        emb_orig = F.normalize(emb_orig, dim=1)
        emb_aug = F.normalize(emb_aug, dim=1)

        # Stack for contrastive loss
        features = torch.stack([emb_orig, emb_aug], dim=1)

        if self.enable_loss_weighting:
            # Compute sample importance from attribution 
            sample_importance = feat_weight.squeeze()

            # Compute contrastive loss, standard
            loss = self.criterion(features, combined_y)

            # Weight loss by sample importance
            mean_importance = sample_importance.mean()
            importance_weight = 1.0 + self.loss_weight_alpha * (mean_importance - 0.5)
            loss = loss * importance_weight
        else:
            # Standard contrastive loss
            loss = self.criterion(features, combined_y)

        return loss
