import torch
import torch.nn as nn
import torch.nn.functional as F

class AttributionProjector(nn.Module):
    def __init__(self, spatial_dim, channel_dim, proj_type='learned', n_prototypes=16):
        super().__init__()
        self.proj_type = proj_type
        self.channel_dim = channel_dim
        self.spatial_dim = spatial_dim

        if proj_type == 'learned':
            # learned projection layer, using small initialization to avoid destroying original features
            self.projection = nn.Sequential(
                nn.Linear(spatial_dim, channel_dim * 2),
                nn.LayerNorm(channel_dim * 2),
                nn.ReLU(),
                nn.Linear(channel_dim * 2, channel_dim)
            )
            with torch.no_grad():
                self.projection[0].weight.data *= 0.01
                self.projection[0].bias.data.zero_()
                self.projection[3].weight.data *= 0.01
                self.projection[3].bias.data.zero_()
                
        elif proj_type == 'attention':
            # Self-attention on attribution, no feature dependency
            self.query = nn.Linear(spatial_dim, channel_dim // 4)
            self.key = nn.Linear(spatial_dim, channel_dim // 4)
            self.value = nn.Linear(spatial_dim, channel_dim)
            
        elif proj_type == 'adaptive_pool':
            # use adaptive pooling 
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.expand = nn.Linear(1, channel_dim)
            nn.init.constant_(self.expand.weight, 0.01)
            nn.init.zeros_(self.expand.bias)

        elif proj_type == 'cosine':
            # Learn K prototypes in attribution space, spatial_dim
            self.n_prototypes = n_prototypes
            self.prototypes = nn.Parameter(torch.randn(n_prototypes, spatial_dim))
            nn.init.xavier_normal_(self.prototypes)

            # Map prototype similarities to channel weights
            self.fc = nn.Linear(n_prototypes, channel_dim)
            nn.init.xavier_uniform_(self.fc.weight, gain=0.01)
            nn.init.zeros_(self.fc.bias)

        elif proj_type == 'metric':
            # Metric learning, Learn Mahalanobis-like metric for attribution space
            self.metric_transform = nn.Linear(spatial_dim, spatial_dim, bias=False)
            nn.init.eye_(self.metric_transform.weight)  # Start from identity
            self.metric_transform.weight.data *= 0.1     # Small perturbation

            # Map transformed attribution to channel weights
            self.fc = nn.Sequential(
                nn.Linear(spatial_dim, channel_dim * 2),
                nn.ReLU(),
                nn.Linear(channel_dim * 2, channel_dim)
            )
            # Small initialization
            nn.init.xavier_uniform_(self.fc[0].weight, gain=0.01)
            nn.init.zeros_(self.fc[0].bias)
            nn.init.xavier_uniform_(self.fc[2].weight, gain=0.01)
            nn.init.zeros_(self.fc[2].bias)
    
    def forward(self, attr_map, features=None):
        B = attr_map.shape[0]
        
        if self.proj_type == 'learned':
            # Flatten attribution map
            attr_flat = attr_map.view(B, -1)  
            # Project to channel dimension
            attr_weights = self.projection(attr_flat)  
            # use tanh to limit the range, avoid too large modulation
            attr_weights = torch.tanh(attr_weights)
            
        elif self.proj_type == 'attention':
            attr_flat = attr_map.view(B, -1)  

            q = self.query(attr_flat) 
            k = self.key(attr_flat)    
            v = self.value(attr_flat) 

            # Scaled dot-product attention
            attention = F.softmax(torch.sum(q * k, dim=1, keepdim=True) / (self.channel_dim ** 0.5), dim=1)
            attr_weights = torch.tanh(attention * v)
            
        elif self.proj_type == 'adaptive_pool':
            pooled = self.pool(attr_map).view(B, 1)  
            attr_weights = self.expand(pooled)  
            attr_weights = torch.tanh(attr_weights)

        elif self.proj_type == 'cosine':
            # Model attribution maps as points on unit sphere
            attr_flat = attr_map.view(B, -1)  

            # L2 normalize to project onto unit hypersphere, manifold constraint
            attr_norm = F.normalize(attr_flat, p=2, dim=1)  
            proto_norm = F.normalize(self.prototypes, p=2, dim=1)

            # Compute cosine similarity to each prototype, geometry-aware metric
            similarity = torch.matmul(attr_norm, proto_norm.T)  

            # Map similarity patterns to channel weights
            attr_weights = self.fc(similarity) 
            attr_weights = torch.tanh(attr_weights)

        elif self.proj_type == 'metric':
            attr_flat = attr_map.view(B, -1) 

            # Apply learned metric transformation, task-adaptive Mahalanobis-like distance
            transformed = self.metric_transform(attr_flat)  

            # Distance from origin captures attribution magnitude in learned metric space
            distance = torch.norm(transformed, p=2, dim=1, keepdim=True) 

            # Normalize by distance to make weights scale-invariant, map to channel weights via learned projection
            normalized = transformed / (distance + 1e-6)  
            attr_weights = self.fc(normalized) 
            attr_weights = torch.tanh(attr_weights)

        return attr_weights