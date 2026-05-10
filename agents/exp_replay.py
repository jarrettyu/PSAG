import torch
from torch.utils import data
from utils.buffer.buffer import Buffer
from agents.base import ContinualLearner
from continuum.data_utils import dataset_transform
from utils.setup_elements import transforms_match
from utils.utils import maybe_cuda, AverageMeter
from utils.utils import cal_and_draw_integrated_gradients, draw_ig_norm_list
import numpy as np
import time
from collections import deque

from utils.utils import get_attribution_map
import torch.nn.functional as F
import copy
from utils.manifold_utils import (
    project_to_manifold,
    get_manifold_attribution,
    apply_xai_attention,
    manifold_xai_forward
)

class ExperienceReplay(ContinualLearner):
    def __init__(self, model, opt, params):
        super(ExperienceReplay, self).__init__(model, opt, params)
        self.buffer = Buffer(model, params)
        self.mem_size = params.mem_size
        self.eps_mem_batch = params.eps_mem_batch
        self.mem_iters = params.mem_iters
        
        # Attribution augmentation with frozen model
        if params.attr_data_aug or params.attr_feature_aug:
            self.frozen_model = None

        # XAI-guided loss weighting
        self.enable_loss_weighting = getattr(params, 'enable_loss_weighting', False)
        if self.enable_loss_weighting:
            self.loss_weight_alpha = getattr(params, 'loss_weight_alpha', 1.0)
            # Need frozen model for stable attribution
            if not hasattr(self, 'frozen_model') or self.frozen_model is None:
                self.frozen_model = None  

        # ER-ACE initialization
        if params.if_ace:
            # Track seen labels
            self.seen_so_far = maybe_cuda(torch.LongTensor(size=(0,)), self.cuda)
            # Ensure task-free setting
            if not params.task_free:
                print('Setting ER-ACE as task-free')
                params.task_free = True
                
        # ER-LAS initialization
        elif params.if_las:
            # Setup label frequency tracking
            self.label_freq_record = maybe_cuda(torch.zeros((1, self.params.num_classes)), self.cuda)
            self.label_freq_deque = deque()

    def _compute_xai_weighted_loss(self, logits, labels, x, y):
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
            importance = attributions.abs().sum(dim=[1, 2, 3])

            # Normalize to [0, 1] per batch
            imp_min = importance.min()
            imp_max = importance.max()
            if imp_max - imp_min > 1e-8:
                importance_norm = (importance - imp_min) / (imp_max - imp_min)
            else:
                importance_norm = torch.ones_like(importance) * 0.5

            # Compute sample weights
            sample_weights = 1.0 + self.loss_weight_alpha * importance_norm  

        # Compute per-sample loss
        loss_per_sample = F.cross_entropy(logits, labels, reduction='none') 

        # Weight and normalize
        weighted_loss = loss_per_sample * sample_weights

        # Normalize by sum of weights to keep loss scale consistent
        final_loss = weighted_loss.sum() / sample_weights.sum()

        return final_loss

    def train_learner(self, x_train, y_train, **kwargs):
        self.before_train(x_train, y_train)
        # Set up loader
        train_dataset = dataset_transform(x_train, y_train, transform=transforms_match[self.data])
        train_loader = data.DataLoader(train_dataset, batch_size=self.batch, shuffle=True, num_workers=0,
                                       drop_last=True)
        # Set up model
        self.model = self.model.train()

        # Initialize frozen model for attribution or loss weighting
        if self.params.attr_data_aug or self.params.attr_feature_aug or self.enable_loss_weighting:
            if self.frozen_model is None:
                self.frozen_model = copy.deepcopy(self.model)
                for param in self.frozen_model.parameters():
                    param.requires_grad = False
                self.frozen_model.eval()
                if self.enable_loss_weighting:
                    print("[Loss Weighting] Frozen model initialized for XAI-guided loss weighting")

        # Setup tracker
        losses_batch = AverageMeter()
        losses_mem = AverageMeter()
        acc_batch = AverageMeter()
        acc_mem = AverageMeter()

        for ep in range(self.epoch):
            for i, batch_data in enumerate(train_loader):
                # Batch update
                batch_x, batch_y = batch_data
                batch_x = maybe_cuda(batch_x, self.cuda)
                batch_y = maybe_cuda(batch_y, self.cuda)

                if self.params.attr_type == "integrated":
                    batch_x = batch_x.float()
                
                # Update frozen model for first and later phase
                if self.params.attr_data_aug or self.params.attr_feature_aug or self.enable_loss_weighting:
                    if i % self.params.update_freq == 0 and i > 0:
                        with torch.no_grad():
                            if self.task_seen == 0:
                                # First phase
                                update_rate = self.params.init_update_rate
                            else:
                                # Later phase
                                update_rate = self.params.later_update_rate

                            for current_param, frozen_param in zip(self.model.parameters(), self.frozen_model.parameters()):
                                frozen_param.data.mul_(1 - update_rate).add_(current_param.data, alpha=update_rate)

                # ER-LAS processing 
                if self.params.if_las:
                    # Get memory samples
                    mem_x, mem_y = self.buffer.retrieve(x=batch_x, y=batch_y)
                    if mem_x.size(0) > 0:
                        mem_x = maybe_cuda(mem_x, self.cuda)
                        mem_y = maybe_cuda(mem_y, self.cuda)
                        cat_inputs = torch.cat((batch_x, mem_x))
                        cat_labels = torch.cat((batch_y, mem_y))
                    else:
                        cat_inputs = batch_x
                        cat_labels = batch_y

                    # Calculate label frequency
                    label_freq = torch.zeros((1, self.params.num_classes), dtype=torch.float32)
                    label_freq = maybe_cuda(label_freq, self.cuda)
                    for l in cat_labels:
                        label_freq[0, l] += 1

                    # Update label frequency record with sliding window
                    self.label_freq_record += label_freq
                    self.label_freq_deque.append(label_freq)
                    while len(self.label_freq_deque) > self.params.window_length:
                        self.label_freq_record -= self.label_freq_deque.popleft()

                    # Forward pass 
                    logits = self.model.forward(cat_inputs)

                    # Apply LAS frequency-based adjustments
                    adjustments = self.params.tau * torch.log(self.label_freq_record + 1e-50)
                    adjusted_logits = logits + adjustments

                    # Calculate loss with adjusted logits
                    loss = self.criterion(adjusted_logits, cat_labels)

                    # Optimization step 
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()

                    # Update trackers
                    losses_batch.update(loss, cat_labels.size(0))
                    _, pred_label = torch.max(adjusted_logits, 1)
                    correct_cnt = (pred_label == cat_labels).sum().item() / cat_labels.size(0)
                    acc_batch.update(correct_cnt, cat_labels.size(0))

                    # Update memory metrics if memory samples were used
                    if mem_x.size(0) > 0:
                        mem_pred = pred_label[batch_y.size(0):]
                        mem_correct = (mem_pred == mem_y).sum().item() / mem_y.size(0)
                        acc_mem.update(mem_correct, mem_y.size(0))
                        losses_mem.update(loss, mem_y.size(0))

                    # Update buffer inside LAS branch 
                    self.buffer.update(batch_x, batch_y)

                # Regular ER or ER-ACE processing
                else:
                    for j in range(self.mem_iters):
                        # Get memory samples first, needed for unified augmentation
                        mem_x, mem_y = self.buffer.retrieve(x=batch_x, y=batch_y)
                        has_memory = mem_x.size(0) > 0
                        if has_memory:
                            mem_x = maybe_cuda(mem_x, self.cuda)
                            mem_y = maybe_cuda(mem_y, self.cuda)

                        # Attribution augmentation
                        if self.params.attr_data_aug or self.params.attr_feature_aug:
                            if hasattr(self.params, 'use_manifold') and self.params.use_manifold:
                                # Use the integrated manifold pipeline
                                if has_memory:
                                    # Process combined batch with manifold framework
                                    combined_x = torch.cat([batch_x, mem_x], dim=0)
                                    combined_y = torch.cat([batch_y, mem_y], dim=0)

                                    # Determine attention level based on aug type
                                    attn_level = 'feature' if getattr(self.params, 'attr_feature_aug', False) else 'input'

                                    combined_logits, info = manifold_xai_forward(
                                        model=self.model,
                                        frozen_model=self.frozen_model,
                                        x=combined_x,
                                        y=combined_y,
                                        use_manifold=self.params.use_manifold,
                                        use_xai=True,
                                        use_attention=getattr(self.params, 'use_attention', True),
                                        xai_weight=getattr(self.params, 'manifold_xai_weight', 1.0),
                                        attention_type=getattr(self.params, 'attention_type', 'both'),
                                        temperature=getattr(self.params, 'temperature', 1.0),
                                        attention_level=attn_level
                                    )

                                    # Split back to batch and memory
                                    batch_size = batch_x.size(0)
                                    logits = combined_logits[:batch_size]
                                    mem_logits = combined_logits[batch_size:]
                                else:
                                    # Process batch only with manifold framework
                                    attn_level = 'feature' if getattr(self.params, 'attr_feature_aug', False) else 'input'

                                    logits, info = manifold_xai_forward(
                                        model=self.model,
                                        frozen_model=self.frozen_model,
                                        x=batch_x,
                                        y=batch_y,
                                        use_manifold=self.params.use_manifold,
                                        use_xai=True,
                                        use_attention=getattr(self.params, 'use_attention', True),
                                        xai_weight=getattr(self.params, 'manifold_xai_weight', 1.0),
                                        attention_type=getattr(self.params, 'attention_type', 'both'),
                                        temperature=getattr(self.params, 'temperature', 1.0),
                                        attention_level=attn_level
                                    )
                                    mem_logits = None

                            #  Unified Augmentation, compute on combined batch
                            elif hasattr(self.params, 'unified_augmentation') and self.params.unified_augmentation and has_memory:
                                # Combine batch and memory
                                combined_x = torch.cat([batch_x, mem_x], dim=0)
                                combined_y = torch.cat([batch_y, mem_y], dim=0)

                                # Compute attribution once on combined batch
                                self.model.eval()
                                with torch.no_grad():
                                    combined_attributions = get_attribution_map(self.frozen_model, combined_x, combined_y, type=self.params.attr_type)

                                combined_attr_map = torch.sum(torch.abs(combined_attributions), dim=1, keepdim=True)
                                for b in range(combined_attr_map.size(0)):
                                    combined_attr_map[b] = (combined_attr_map[b] - combined_attr_map[b].min()) / (combined_attr_map[b].max() - combined_attr_map[b].min() + 1e-8)

                                combined_attr_map = torch.sigmoid((combined_attr_map - self.params.data_aug_threshold) * 10)

                                # Apply augmentation to combined batch
                                if self.params.attr_data_aug:
                                    combined_x = combined_x * (1 + self.params.data_aug_weight * combined_attr_map)
                                    combined_x = torch.clamp(combined_x, 0, 1)

                                    if not self.params.attr_feature_aug:
                                        combined_logits = self.model.forward(combined_x)

                                if self.params.attr_feature_aug:
                                    combined_features = self.model.features(combined_x)
                                    B = combined_attr_map.shape[0]
                                    combined_attr_weights = combined_attr_map.view(B, -1)
                                    mapping_weight = torch.nn.Parameter(torch.randn(combined_attr_weights.shape[-1], combined_features.shape[-1])).to(combined_attr_map.device)
                                    combined_attr_feature_weights = torch.matmul(combined_attr_weights, mapping_weight)
                                    combined_enhanced_features = combined_features * (1 + self.params.feature_aug_weight * combined_attr_feature_weights)
                                    combined_logits = self.model.linear(combined_enhanced_features)

                                self.model.train()

                                # Split back to batch and memory
                                batch_size = batch_x.size(0)
                                logits = combined_logits[:batch_size]
                                mem_logits = combined_logits[batch_size:]

                            #  aug memory only 
                            elif hasattr(self.params, 'aug_memory_only') and self.params.aug_memory_only:
                                # Current batch no augmentation
                                logits = self.model.forward(batch_x)

                                # Memory with augmentation 
                                mem_logits = None  

                            # Original Augment current batch only
                            else:
                                # Attribution with frozen model
                                self.model.eval()
                                with torch.no_grad():
                                    attributions = get_attribution_map(self.frozen_model, batch_x, batch_y, type=self.params.attr_type)

                                attr_map = torch.sum(torch.abs(attributions), dim=1, keepdim=True)
                                for b in range(attr_map.size(0)):
                                    attr_map[b] = (attr_map[b] - attr_map[b].min()) / (attr_map[b].max() - attr_map[b].min() + 1e-8)

                                # soft mask
                                attr_map = torch.sigmoid((attr_map - self.params.data_aug_threshold) * 10)

                                # Data augmentation
                                if self.params.attr_data_aug:
                                    batch_x = batch_x * (1 + self.params.data_aug_weight * attr_map)
                                    batch_x = torch.clamp(batch_x, 0, 1)

                                    if not self.params.attr_feature_aug:
                                        logits = self.model.forward(batch_x)

                                # Feature augmentation
                                if self.params.attr_feature_aug:
                                    features = self.model.features(batch_x)
                                    B = attr_map.shape[0]
                                    attr_weights = attr_map.view(B, -1)
                                    mapping_weight = torch.nn.Parameter(torch.randn(attr_weights.shape[-1], features.shape[-1])).to(attr_map.device)
                                    attr_feature_weights = torch.matmul(attr_weights, mapping_weight)
                                    enhanced_features = features * (1 + self.params.feature_aug_weight * attr_feature_weights)
                                    logits = self.model.linear(enhanced_features)

                                self.model.train()
                                mem_logits = None  
                        else:
                            logits = self.model.forward(batch_x)
                            mem_logits = None  

                        # ER-ACE processing
                        if self.params.if_ace:
                            # Get currently present classes and update seen_so_far
                            present = batch_y.unique()
                            present = maybe_cuda(present, self.cuda)
                            self.seen_so_far = torch.cat([self.seen_so_far, present]).unique()

                            # Create mask
                            mask = torch.zeros_like(logits)
                            mask[:, present] = 1
                            max_seen_class_idx = self.seen_so_far.max()
                            if max_seen_class_idx < logits.shape[1]:  # Only mask when there are unseen classes
                                mask[:, max_seen_class_idx+1:] = 1  # Unmask classes higher than max seen class

                            # Apply mask only when needed 
                            if self.task_seen > 0 or self.params.task_free:
                                logits = logits.masked_fill(mask == 0, -1e9)

                        # Compute loss with optional XAI-guided weighting
                        if self.enable_loss_weighting:
                            loss = self._compute_xai_weighted_loss(logits, batch_y, batch_x, batch_y)
                        else:
                            loss = self.criterion(logits, batch_y)

                        # Apply knowledge distillation if enabled
                        if self.params.trick['kd_trick']:
                            loss = 1 / (self.task_seen + 1) * loss + (1 - 1 / (self.task_seen + 1)) * \
                                   self.kd_manager.get_kd_loss(logits, batch_x)
                        if self.params.trick['kd_trick_star']:
                            loss = 1/((self.task_seen + 1) ** 0.5) * loss + \
                               (1 - 1/((self.task_seen + 1) ** 0.5)) * self.kd_manager.get_kd_loss(logits, batch_x)

                        # Update trackers
                        _, pred_label = torch.max(logits, 1)
                        correct_cnt = (pred_label == batch_y).sum().item() / batch_y.size(0)
                        acc_batch.update(correct_cnt, batch_y.size(0))
                        losses_batch.update(loss, batch_y.size(0))

                        # Memory update
                        loss_mem = None
                        if has_memory:
                            # Check if mem_logits already computed, unified augmentation mode
                            if mem_logits is None:
                                # Attribution augmentation for memory samples
                                if self.params.attr_data_aug or self.params.attr_feature_aug:
                                    # Attribution with frozen model
                                    self.model.eval()
                                    with torch.no_grad():
                                        mem_attributions = get_attribution_map(self.frozen_model, mem_x, mem_y, type=self.params.attr_type)

                                    mem_attr_map = torch.sum(torch.abs(mem_attributions), dim=1, keepdim=True)
                                    for b in range(mem_attr_map.size(0)):
                                        mem_attr_map[b] = (mem_attr_map[b] - mem_attr_map[b].min()) / (mem_attr_map[b].max() - mem_attr_map[b].min() + 1e-8)

                                    # soft mask
                                    mem_attr_map = torch.sigmoid((mem_attr_map - self.params.data_aug_threshold) * 10)

                                    # Memory data augmentation
                                    if self.params.attr_data_aug:
                                        mem_x = mem_x * (1 + self.params.data_aug_weight * mem_attr_map)
                                        mem_x = torch.clamp(mem_x, 0, 1)

                                        if not self.params.attr_feature_aug:
                                            mem_logits = self.model.forward(mem_x)

                                    # Memory feature augmentation
                                    if self.params.attr_feature_aug:
                                        mem_features = self.model.features(mem_x)
                                        B = mem_attr_map.shape[0]
                                        mem_attr_weights = mem_attr_map.view(B, -1)
                                        mapping_weight = torch.nn.Parameter(torch.randn(mem_attr_weights.shape[-1], mem_features.shape[-1])).to(mem_attr_map.device)
                                        mem_attr_feature_weights = torch.matmul(mem_attr_weights, mapping_weight)
                                        mem_enhanced_features = mem_features * (1 + self.params.feature_aug_weight * mem_attr_feature_weights)

                                        mem_logits = self.model.linear(mem_enhanced_features)

                                    self.model.train()
                                else:
                                    # Normal forward without attribution augmentation
                                    mem_logits = self.model.forward(mem_x)

                            # Compute memory loss, with optional XAI-guided weighting
                            if self.enable_loss_weighting:
                                loss_mem = self._compute_xai_weighted_loss(mem_logits, mem_y, mem_x, mem_y)
                            else:
                                loss_mem = self.criterion(mem_logits, mem_y)

                            # Apply knowledge distillation if enabled
                            if self.params.trick['kd_trick']:
                                loss_mem = 1 / (self.task_seen + 1) * loss_mem + (1 - 1 / (self.task_seen + 1)) * \
                                       self.kd_manager.get_kd_loss(mem_logits, mem_x)
                            if self.params.trick['kd_trick_star']:
                                loss_mem = 1 / ((self.task_seen + 1) ** 0.5) * loss_mem + \
                                   (1 - 1 / ((self.task_seen + 1) ** 0.5)) * self.kd_manager.get_kd_loss(mem_logits, mem_x)

                            # Update trackers
                            losses_mem.update(loss_mem, mem_y.size(0))
                            _, pred_label = torch.max(mem_logits, 1)
                            correct_cnt = (pred_label == mem_y).sum().item() / mem_y.size(0)
                            acc_mem.update(correct_cnt, mem_y.size(0))

                        self.opt.zero_grad()
                        if loss_mem is not None:
                            #  Manifold or unified mode, both losses share the same computation graph
                            if (hasattr(self.params, 'use_manifold') and self.params.use_manifold and has_memory) or \
                               (hasattr(self.params, 'unified_augmentation') and self.params.unified_augmentation and has_memory):
                                total_loss = loss + loss_mem
                                total_loss.backward()
                            else:
                                # Separate mode backward separately
                                loss.backward()
                                loss_mem.backward()
                        else:
                            loss.backward()

                        # Gradient clipping to avoid exploding gradient
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                        # ASER 
                        if self.params.update == 'ASER' or self.params.retrieve == 'ASER':
                            # Opt update
                            self.opt.zero_grad()
                            combined_batch = torch.cat((mem_x, batch_x))
                            combined_labels = torch.cat((mem_y, batch_y))
                            combined_logits = self.model.forward(combined_batch)
                            loss_combined = self.criterion(combined_logits, combined_labels)
                            loss_combined.backward()
                            self.opt.step()
                        else:
                            self.opt.step()

                    # Update memory buffer only for non-LAS branch
                    self.buffer.update(batch_x, batch_y)

                # Print progress logs
                if i % 100 == 1 and self.verbose:
                    print(
                        '==>>> it: {}, avg. loss: {:.6f}, '
                        'running train acc: {:.3f}'
                            .format(i, losses_batch.avg(), acc_batch.avg())
                    )
                    print(
                        '==>>> it: {}, mem avg. loss: {:.6f}, '
                        'running mem acc: {:.3f}'
                            .format(i, losses_mem.avg(), acc_mem.avg())
                    )
        
        self.after_train()