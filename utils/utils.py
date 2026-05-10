import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models

import captum
from captum.attr import IntegratedGradients, DeepLift, InputXGradient
from captum.attr import visualization as viz
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import time
import os
from torchvision.utils import make_grid, save_image
import seaborn as sns
import pandas as pd
import pickle

def maybe_cuda(what, use_cuda=True, **kw):
    """
    Moves `what` to CUDA and returns it, if `use_cuda` and it's available.
        Args:
            what (object): any object to move to eventually gpu
            use_cuda (bool): if we want to use gpu or cpu.
        Returns
            object: the same object but eventually moved to gpu.
    """

    if use_cuda is not False and torch.cuda.is_available():
        what = what.cuda()
    return what


def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0
        self.count = 0

    def update(self, val, n):
        self.sum += val * n
        self.count += n

    def avg(self):
        if self.count == 0:
            return 0
        return float(self.sum) / self.count


def mini_batch_deep_features(model, total_x, num):
    """
        Compute deep features with mini-batches.
            Args:
                model (object): neural network.
                total_x (tensor): data tensor.
                num (int): number of data.
            Returns
                deep_features (tensor): deep feature representation of data tensor.
    """
    is_train = False
    if model.training:
        is_train = True
        model.eval()
    if hasattr(model, "features"):
        model_has_feature_extractor = True
    else:
        model_has_feature_extractor = False
        # delete the last fully connected layer
        modules = list(model.children())[:-1]
        # make feature extractor
        model_features = torch.nn.Sequential(*modules)

    with torch.no_grad():
        bs = 64
        num_itr = num // bs + int(num % bs > 0)
        sid = 0
        deep_features_list = []
        for i in range(num_itr):
            eid = sid + bs if i != num_itr - 1 else num
            batch_x = total_x[sid: eid]

            if model_has_feature_extractor:
                batch_deep_features_ = model.features(batch_x)
            else:
                batch_deep_features_ = torch.squeeze(model_features(batch_x))

            deep_features_list.append(batch_deep_features_.reshape((batch_x.size(0), -1)))
            sid = eid
        if num_itr == 1:
            deep_features_ = deep_features_list[0]
        else:
            deep_features_ = torch.cat(deep_features_list, 0)
    if is_train:
        model.train()
    return deep_features_


def euclidean_distance(u, v):
    euclidean_distance_ = (u - v).pow(2).sum(1)
    return euclidean_distance_


def ohe_label(label_tensor, dim, device="cpu"):
    # Returns one-hot-encoding of input label tensor
    n_labels = label_tensor.size(0)
    zero_tensor = torch.zeros((n_labels, dim), device=device, dtype=torch.long)
    return zero_tensor.scatter_(1, label_tensor.reshape((n_labels, 1)), 1)


def nonzero_indices(bool_mask_tensor):
    # Returns tensor which contains indices of nonzero elements in bool_mask_tensor
    return bool_mask_tensor.nonzero(as_tuple=True)[0]


class EarlyStopping():
    def __init__(self, min_delta, patience, cumulative_delta):
        self.min_delta = min_delta
        self.patience = patience
        self.cumulative_delta = cumulative_delta
        self.counter = 0
        self.best_score = None

    def step(self, score):
        if self.best_score is None:
            self.best_score = score
        elif score <= self.best_score + self.min_delta:
            if not self.cumulative_delta and score > self.best_score:
                self.best_score = score
            self.counter += 1
            if self.counter >= self.patience:
                return True
        else:
            self.best_score = score
            self.counter = 0
        return False

    def reset(self):
        self.counter = 0
        self.best_score = None

def cal_and_draw_integrated_gradients(model, input, logits, target, if_mem = False, model_name='model', if_draw = False, if_save = False, task_seen_id = 0, if_time = True, ig_steps=50, iter=0, draw_freq = 100, deeplift = False):
    if if_time:
        cur_time = time.time()

    batch_size = input.shape[0]

    if deeplift:
        dl = DeepLift(model)
        #input.requires_grad = True
        attributions_ig, approximation_error = dl.attribute(input, target=target, return_convergence_delta=True)
    else:
        # Initialize the attribution algorithm with the model
        integrated_gradients = IntegratedGradients(model)
        attributions_ig, approximation_error = integrated_gradients.attribute(input, target=target, n_steps=ig_steps, return_convergence_delta=True)


    if if_time and ((iter+1) % draw_freq == 0):
        print('spend {:4f} time to calculate the IG with {} steps, mem = {}'.format(time.time() - cur_time, ig_steps, if_mem))
        cur_time = time.time()

    if if_draw and ((iter+1) % draw_freq == 0):
        # from white to blue 
        default_cmap = LinearSegmentedColormap.from_list('custom blue',
                                                        [(0, '#ffffff'),
                                                        (0.25, '#0000ff'),
                                                        (1, '#0000ff')], N=256)

        for i in range(batch_size):
            # Create a figure with two subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

            # Show the i-th original image in the batch for comparison
            _ = viz.visualize_image_attr(None, np.transpose(input[i].cpu().detach().numpy(), (1,2,0)),
                                method="original_image", title="Original Image", plt_fig_axis=(fig, ax1), use_pyplot=False)

            if deeplift:
                name = 'DeepLIFT'
            else:
                name = 'Integrated Gradients'

            # sign = all for both positive and negative
            _  = viz.visualize_image_attr(np.transpose(attributions_ig[i].cpu().detach().numpy(), (1,2,0)),
                                        np.transpose(input[i].cpu().detach().numpy(), (1,2,0)),
                                        method='heat_map',
                                        cmap=default_cmap,
                                        show_colorbar=True,
                                        sign='positive',
                                        title=name,
                                        plt_fig_axis=(fig, ax2), use_pyplot=False)
            plt.tight_layout()
            
            if if_save:
                save_path = 'save/' + model_name + '/task_{}'.format(str(task_seen_id)) + '/iter_{}/'.format(iter)
                if not os.path.exists(save_path):
                    os.makedirs(save_path)
                if if_mem:
                    fig.savefig(save_path + '/visual_{}_mem.pdf'.format(i), bbox_inches='tight')
                else:
                    fig.savefig(save_path + '/visual_{}.pdf'.format(i), bbox_inches='tight')
            plt.close(fig)

        if if_time:
            print('spend {:4f} time to generate the IG image, mem = {}'.format(time.time() - cur_time, if_mem))

    return attributions_ig

def draw_ig_norm_list(cur_norm_list, mem_norm_list, model_name='model'):
    # Ensure lists are of equal length
    min_length = min(len(cur_norm_list), len(mem_norm_list))
    cur_norm_list = cur_norm_list[:min_length]
    mem_norm_list = mem_norm_list[:min_length]

    # Create a DataFrame for Seaborn
    df = pd.DataFrame({
        'Iteration': range(1, min_length + 1),
        'Current Norm': cur_norm_list,
        'Memory Norm': mem_norm_list
    })
    
    # Melt the DataFrame to long format
    df_melted = pd.melt(df, id_vars=['Iteration'], 
                        value_vars=['Current Norm', 'Memory Norm'],
                        var_name='Norm Type', value_name='Norm Value')

    # Set up the plot style
    sns.set_style("whitegrid")
    plt.figure(figsize=(12, 7))

    # Create the line plot
    sns.lineplot(data=df_melted, x='Iteration', y='Norm Value', hue='Norm Type', style='Norm Type')

    # Customize the plot
    plt.title('Attribution Norm Curves', fontsize=18)
    plt.xlabel('Iteration', fontsize=14)
    plt.ylabel('Norm Value', fontsize=14)
    plt.legend(title='Norm Type', fontsize=12, title_fontsize=13)

    # Set y-axis to start from 0
    plt.ylim(bottom=0)

    # Save the plot
    save_path = os.path.join('save', model_name)
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, 'attr_norm_list.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {os.path.join(save_path, 'attr_norm_list.pdf')}")

    # save the list
    with open(os.path.join(save_path, 'cur_norm_list.pkl'), 'wb') as f:
        pickle.dump(cur_norm_list, f)
    with open(os.path.join(save_path, 'mem_norm_list.pkl'), 'wb') as f:
        pickle.dump(mem_norm_list, f)
    print(f"cur_norm_list and mem_norm_list saved to {save_path}")

def calc_entropy(input_tensor):
    # right dimension
    input_tensor = input_tensor / input_tensor.sum(dim=1, keepdim=True)
    # log(softmax) and softmax
    log_probs = torch.log(input_tensor + 1e-10) 
    # entropy
    p_log_p = input_tensor * log_probs
    entropy = -p_log_p.sum(dim=1).mean() 
    return entropy

def gaussian_blur(img, kernel_size=15, sigma=5.0):
    """Apply Gaussian blur to image tensor [C, H, W]"""
    import torch.nn.functional as F
    import math
    
    # Create Gaussian kernel
    x_cord = torch.arange(kernel_size).float()
    x_grid = x_cord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1)
    
    mean = (kernel_size - 1) / 2.
    variance = sigma ** 2.
    gaussian_kernel = (1. / (2. * math.pi * variance)) * \
                      torch.exp(-torch.sum((xy_grid - mean) ** 2., dim=-1) / (2 * variance))
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
    
    # Reshape to depthwise convolutional weight
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(img.shape[0], 1, 1, 1)
    
    padding = kernel_size // 2
    blurred = F.conv2d(img.unsqueeze(0), gaussian_kernel.to(img.device), 
                       padding=padding, groups=img.shape[0])
    return blurred.squeeze(0)

def get_attribution_map(model, x, y, type="deeplift", steps=20, baseline_type="gray"):
    # Save original model mode
    original_mode = model.training
    model.eval()
    x = x.float()
    
    # Create baseline based on type
    if baseline_type == "black":
        baseline = torch.zeros_like(x)
    elif baseline_type == "gray":
        baseline = torch.ones_like(x) * 0.5
    elif baseline_type == "blur":
        # Gaussian blur as baseline 
        import torch.nn.functional as F
        kernel_size = 15
        sigma = 5.0
        baseline = x.clone()
        for i in range(baseline.shape[0]):
            baseline[i] = gaussian_blur(baseline[i], kernel_size, sigma)
    else:
        baseline = torch.ones_like(x) * 0.5  # default to gray
    
    try:
        if type == "deeplift":
            # Use DeepLift from captum
            dl = DeepLift(model)
            attribution = dl.attribute(x, baselines=baseline, target=y)
        
        elif type == "integrated":
            # Use IntegratedGradients from captum
            ig = IntegratedGradients(model)
            attribution, _ = ig.attribute(x, baselines=baseline, target=y, n_steps=steps, return_convergence_delta=True)
        
        elif type == "gradient":
            # Use InputXGradient from captum 
            ixg = InputXGradient(model)
            attribution = ixg.attribute(x, target=y)
        
        else:
            raise ValueError('Not a valid attribution method type. Choose from "deeplift", "integrated", or "gradient"')
    
    except Exception as e:
        print(f"Captum attribution error: {e}")
        print("Falling back to simple input*gradient method")
        
        # Simple fallback method
        x_grad = x.detach().clone()
        x_grad.requires_grad_(True)
        
        output = model(x_grad)
        selected_output = torch.gather(output, 1, y.unsqueeze(1)).squeeze()
        
        try:
            grads = torch.autograd.grad(torch.sum(selected_output), x_grad)[0]
            attribution = grads * x_grad
        except:
            print("Fallback method also failed. Returning zero attributions.")
            attribution = torch.zeros_like(x)
    
    # Restore model mode
    model.train(original_mode)
    
    return attribution.float() 

def visualize_attr_compare(model, ref_model, buffer, params, train_loader, task_id: int, batch_id: int = 0, cuda: bool = False, save_root: str = 'figs', model_task_id: int = None, saved_batches: dict = None):
    import copy as _copy

    # Ensure models in eval
    model.eval()
    if ref_model is None:
        ref_model = _copy.deepcopy(model)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()

    # Determine which batches to visualize
    batches_to_visualize = {}
    
    if saved_batches is not None:
        # Cross-task visualization, use saved batches from previous tasks
        batches_to_visualize = saved_batches
    else:
        # Current task visualization, get current batch
        it = iter(train_loader)
        batch = None
        for _ in range(batch_id + 1):
            batch = next(it)
        batch_x, batch_y = batch[0], batch[1]
        batch_x = maybe_cuda(batch_x, cuda)
        batch_y = maybe_cuda(batch_y, cuda)

        # get memory batch w.r.t current batch
        mem_x, mem_y = buffer.retrieve(x=batch_x, y=batch_y)
        has_mem = mem_x is not None and hasattr(mem_x, 'size') and mem_x.size(0) > 0
        if has_mem:
            mem_x = maybe_cuda(mem_x, cuda)
            mem_y = maybe_cuda(mem_y, cuda)
        
        batches_to_visualize[task_id] = (batch_x, batch_y, mem_x if has_mem else None, mem_y if has_mem else None)

    def _colorize_attr(attr_map, signed=False, cmap_pos='Blues', cmap_div='bwr', clip_pct=99.5):
        import numpy as _np
        from matplotlib import cm as _cm
        from matplotlib.colors import Normalize as _Normalize, TwoSlopeNorm as _TwoSlopeNorm
        a = attr_map.squeeze(1).detach().cpu().numpy()  
        imgs = []
        for i in range(a.shape[0]):
            ai = a[i]
            if signed:
                vmax = _np.percentile(_np.abs(ai), clip_pct)
                norm = _TwoSlopeNorm(vcenter=0.0, vmin=-float(vmax), vmax=float(vmax))
                color = _cm.get_cmap(cmap_div)(norm(ai))  
            else:
                vmax = _np.percentile(ai, clip_pct)
                norm = _Normalize(vmin=0.0, vmax=max(float(vmax), 1e-8))
                color = _cm.get_cmap(cmap_pos)(norm(ai))  
            imgs.append(torch.from_numpy(color[..., :3]).permute(2, 0, 1))  
        return torch.stack(imgs, dim=0) 

    def _attr_grid(mdl, x, y):
        x_vis = x[:8] if x.size(0) > 8 else x
        y_vis = y[:8] if y.size(0) > 8 else y
        
        attributions = get_attribution_map(mdl, x_vis, y_vis, type=params.attr_type if hasattr(params, 'attr_type') else 'deeplift')
        attr_map = torch.sum(torch.abs(attributions), dim=1, keepdim=True)
        
        # Apply smoothing to reduce noise grid artifacts
        import torch.nn.functional as F
        attr_map = F.avg_pool2d(attr_map, kernel_size=3, stride=1, padding=1)
                
        # per-sample min-max
        a_min = attr_map.amin(dim=(2,3), keepdim=True)
        a_max = attr_map.amax(dim=(2,3), keepdim=True)
        attr_map = (attr_map - a_min) / (a_max - a_min + 1e-8)
        # colorize, non-negative map, single-hue Blues
        colored = _colorize_attr(attr_map, signed=False, cmap_pos='Blues', clip_pct=99.5)
        grid = make_grid(colored, nrow=8, normalize=False)
        return grid

    model_name = getattr(params, 'model_name', 'model')
    save_dir = os.path.join(save_root, model_name, str(task_id))
    os.makedirs(save_dir, exist_ok=True)

    # Visualize each batch
    for vis_task_id, (vis_batch_x, vis_batch_y, vis_mem_x, vis_mem_y) in batches_to_visualize.items():
        if vis_batch_x is None:
            continue
            
        data_suffix = f"_task_{vis_task_id}"
        
        grid_ref_x = _attr_grid(ref_model, vis_batch_x, vis_batch_y)
        save_image(grid_ref_x, os.path.join(save_dir, f'batch_{batch_id}_x_ref_model{data_suffix}.pdf'))
        grid_cur_x = _attr_grid(model, vis_batch_x, vis_batch_y)
        save_image(grid_cur_x, os.path.join(save_dir, f'batch_{batch_id}_x_cur_model{data_suffix}.pdf'))

        if vis_mem_x is not None:
            grid_ref_mem = _attr_grid(ref_model, vis_mem_x, vis_mem_y)
            save_image(grid_ref_mem, os.path.join(save_dir, f'batch_{batch_id}_x_mem_ref_model{data_suffix}.pdf'))
            grid_cur_mem = _attr_grid(model, vis_mem_x, vis_mem_y)
            save_image(grid_cur_mem, os.path.join(save_dir, f'batch_{batch_id}_x_mem_cur_model{data_suffix}.pdf'))

        img_grid = make_grid(vis_batch_x[:8].cpu(), nrow=8, normalize=True)
        save_image(img_grid, os.path.join(save_dir, f'batch_{batch_id}_x_images{data_suffix}.pdf'))
        if vis_mem_x is not None:
            mem_img_grid = make_grid(vis_mem_x[:8].cpu(), nrow=8, normalize=True)
            save_image(mem_img_grid, os.path.join(save_dir, f'batch_{batch_id}_x_mem_images{data_suffix}.pdf'))

    model.train()