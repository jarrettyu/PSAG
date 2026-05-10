import torch
import torch.nn.functional as F
from torch.nn.functional import avg_pool2d


def project_to_manifold(x, manifold_type='hypersphere'):
    if manifold_type == 'hypersphere':
        if x.dim() == 4:
            # normalize per sample across all spatial locations
            B, C, H, W = x.shape
            x_flat = x.view(B, -1)  
            z_flat = F.normalize(x_flat, p=2, dim=1)  
            z = z_flat.view(B, C, H, W)
        else:
            # Tabular or feature, normalize per sample
            z = F.normalize(x, p=2, dim=1)
    else:
        raise NotImplementedError(f"Manifold type {manifold_type} not implemented")

    return z

def project_to_tangent_space(grad, z):
    if grad.dim() == 4:
        # Image, compute inner product over all dimensions except batch
        B, C, H, W = grad.shape
        grad_flat = grad.view(B, -1)  
        z_flat = z.view(B, -1) 

        inner_prod = (grad_flat * z_flat).sum(dim=1, keepdim=True)

        # Project to tangent space
        grad_tangent_flat = grad_flat - inner_prod * z_flat
        grad_tangent = grad_tangent_flat.view(B, C, H, W)
    else:
        # Tabular, feature, simple dot product
        inner_prod = (grad * z).sum(dim=1, keepdim=True)  # [B, 1]
        grad_tangent = grad - inner_prod * z

    return grad_tangent



def get_manifold_attribution(model, x, y, attr_type='gradient', temperature=1.0):
    model.eval()

    # Project to manifold
    z = project_to_manifold(x, manifold_type='hypersphere')

    # Compute gradient on manifold
    z_grad = z.clone().detach().requires_grad_(True)

    with torch.enable_grad():
        logits = model(z_grad)

        # One-hot encoding for target class
        one_hot = torch.zeros_like(logits)
        one_hot.scatter_(1, y.unsqueeze(1), 1.0)

        # Backward to get gradients
        logits.backward(gradient=one_hot)

    grad = z_grad.grad
    # Project to tangent space 
    grad_tangent = project_to_tangent_space(grad, z)

    # Compute attribution, absolute value of tangent gradient
    attr = torch.abs(grad_tangent)

    # Temperature scaling, optional smoothing
    if temperature != 1.0:
        attr = torch.pow(attr, 1.0 / temperature)

    return attr.detach(), z.detach()

def apply_spatial_attention(features, attr_map, attention_weight=1.0):
    # Compute spatial attention weights
    if attr_map.dim() == 4 and attr_map.size(1) > 1:
        spatial_map = attr_map.mean(dim=1, keepdim=True)  
    else:
        spatial_map = attr_map 

    # No complex min-max that can cause issues
    B, _, H, W = spatial_map.shape
    spatial_map_flat = spatial_map.view(B, 1, -1)

    # divide by max
    max_vals = spatial_map_flat.max(dim=2, keepdim=True)[0].unsqueeze(-1)
    spatial_weights = spatial_map / (max_vals + 1e-8) 

    attended = features * (1 - attention_weight + attention_weight * spatial_weights)

    return attended


def apply_channel_attention(features, attr_map, attention_weight=1.0):
    # Compute channel importance
    if attr_map.dim() == 4:
        channel_importance = attr_map.mean(dim=[2, 3])  
    else:
        channel_importance = attr_map

    # normalization, divide by max per sample
    B, C = channel_importance.shape
    max_vals = channel_importance.max(dim=1, keepdim=True)[0]
    channel_weights = channel_importance / (max_vals + 1e-8)  # [0, 1] range

    # Reshape for broadcasting 
    channel_weights = channel_weights.unsqueeze(-1).unsqueeze(-1)

    # weighted blend
    attended = features * (1 - attention_weight + attention_weight * channel_weights)

    return attended


def apply_xai_attention(features, attr_map, attention_type='both', attention_weight=1.0):
    import sys
    if not hasattr(apply_xai_attention, '_debug_printed'):
        print(f"[DEBUG XAI] attention_type={attention_type}, attention_weight={attention_weight}", file=sys.stderr)
        apply_xai_attention._debug_printed = True

    # Check if features are 4D image features or 2D tabular
    if features.dim() == 4:
        # Image features
        if attention_type == 'spatial':
            attended = apply_spatial_attention(features, attr_map, attention_weight)
        elif attention_type == 'channel':
            attended = apply_channel_attention(features, attr_map, attention_weight)
        elif attention_type == 'both':
            spatial_attended = apply_spatial_attention(features, attr_map, attention_weight)
            attended = apply_channel_attention(spatial_attended, attr_map, attention_weight)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
    else:
        # Tabular features 
        if attr_map.dim() == 4:
            # Need to flatten attr_map
            attr_map = attr_map.view(attr_map.size(0), -1)
        weights = F.softmax(attr_map, dim=1)
        attended = features * (1 + attention_weight * weights)

    return attended

def manifold_xai_forward(model, frozen_model, x, y,
                        use_manifold=True,
                        use_xai=True,
                        use_attention=True,
                        xai_weight=1.0,
                        attention_type='both',
                        temperature=1.0,
                        attention_level='feature'):
    info = {}

    # Project to Manifold
    if use_manifold:
        z = project_to_manifold(x, manifold_type='hypersphere')
        info['manifold_data'] = z
    else:
        z = x

    # Compute Manifold-aware XAI
    if use_xai:
        frozen_model.eval()
        with torch.no_grad():
            attr, z_attr = get_manifold_attribution(frozen_model, x, y,
                                                    attr_type='gradient',
                                                    temperature=temperature)
        info['attribution'] = attr
    else:
        attr = None

    model.train()

    if use_xai and use_attention and attr is not None:
        # Choose attention level based on parameter
        if attention_level == 'input':
            if attr.shape != z.shape:
                if attr.shape[1] != z.shape[1]:
                    # Average attr channels to match z channels
                    attr_resized = attr.mean(dim=1, keepdim=True).repeat(1, z.shape[1], 1, 1)
                else:
                    attr_resized = attr
            else:
                attr_resized = attr

            # Normalize attribution 
            attr_norm = attr_resized - attr_resized.min()
            attr_norm = attr_norm / (attr_norm.max() + 1e-8)

            # Concatenate as additional channels
            z_with_attr = torch.cat([z, attr_norm], dim=1)

            info['input_with_attr'] = z_with_attr

            logits = model(z)

        elif attention_level == 'feature':
            # Extract 4D feature maps before pooling
            if hasattr(model, 'features_4d'):
                features_4d = model.features_4d(z)  
                info['features_4d'] = features_4d

                # Resize attribution to match feature dimensions
                if attr.shape[2:] != features_4d.shape[2:]:
                    attr_resized = F.interpolate(attr, size=features_4d.shape[2:],
                                               mode='bilinear', align_corners=False)
                else:
                    attr_resized = attr

                # Apply XAI-guided attention on features
                attended_features = apply_xai_attention(
                    features=features_4d,
                    attr_map=attr_resized,
                    attention_type=attention_type,
                    attention_weight=xai_weight
                )

                info['attended_features'] = attended_features

                attended_features = avg_pool2d(attended_features, 4)
                attended_features = attended_features.view(attended_features.size(0), -1)

                logits = model.linear(attended_features)
            else:
                # if model doesn't have features_4d, use input-level
                z_attended = apply_xai_attention(
                    features=z,
                    attr_map=attr,
                    attention_type=attention_type,
                    attention_weight=xai_weight
                )
                logits = model(z_attended)
        else:
            raise ValueError(f"Unknown attention_level: {attention_level}, must be 'input' or 'feature'")
    else:
        logits = model(z)

    return logits, info

def visualize_manifold_attribution(attr, save_path=None):
    # Average across channels
    attr_vis = attr.mean(dim=1, keepdim=True) 

    # Normalize 
    for b in range(attr_vis.size(0)):
        attr_vis[b] = (attr_vis[b] - attr_vis[b].min()) / (attr_vis[b].max() - attr_vis[b].min() + 1e-8)

    if save_path:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        for i in range(min(4, attr_vis.size(0))):
            plt.subplot(1, 4, i+1)
            plt.imshow(attr_vis[i, 0].cpu().numpy(), cmap='hot')
            plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    return attr_vis

def manifold_xai_with_projector(model, frozen_model, x, y,
                                projector=None,
                                use_projector=False,
                                **kwargs):
    # standard manifold XAI pipeline
    logits, info = manifold_xai_forward(
        model=model,
        frozen_model=frozen_model,
        x=x,
        y=y,
        **kwargs
    )

    # If projector is provided, use it to refine channel weights
    if use_projector and projector is not None:
        attr = info.get('attribution', None)
        features = info.get('features', None)

        if attr is not None and features is not None:
            # Prepare attribution map for projector
            attr_map = attr.mean(dim=1, keepdim=True)

            # Normalize
            for b in range(attr_map.size(0)):
                attr_map[b] = (attr_map[b] - attr_map[b].min()) / (attr_map[b].max() - attr_map[b].min() + 1e-8)

            # Use AttributionProjector to get refined channel weights
            channel_weights = projector(attr_map, features=None) 

            # Apply refined weights to features
            C = features.size(1)
            if features.dim() == 4:
                refined_features = features * (1 + channel_weights.unsqueeze(-1).unsqueeze(-1))
            else:
                refined_features = features * (1 + channel_weights)

            # Re-compute logits with refined features
            logits = model.linear(refined_features)

            info['channel_weights'] = channel_weights
            info['refined_features'] = refined_features

    return logits, info
