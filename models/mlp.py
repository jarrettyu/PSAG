"""
Multi-Layer Perceptron (MLP) for Tabular Data

Interface compatible with ResNet for continual learning agents.
Maintains the same API: features(), logits(), forward()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Simple MLP for tabular data classification

    Args:
        input_dim: Number of input features
        hidden_dims: List of hidden layer dimensions (e.g., [128, 64])
        num_classes: Number of output classes
        dropout: Dropout rate (default: 0.2)
        use_batchnorm: Whether to use batch normalization (default: True)
        bias: Whether to use bias in linear layers (default: True)
    """
    def __init__(self, input_dim, hidden_dims=[128, 64], num_classes=2,
                 dropout=0.2, use_batchnorm=True, bias=True):
        super(MLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.use_batchnorm = use_batchnorm

        # Build hidden layers
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim, bias=bias))

            # Batch normalization (optional)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # Activation
            layers.append(nn.ReLU(inplace=True))

            # Dropout (optional, except for last hidden layer)
            if dropout > 0 and i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        self.hidden_layers = nn.Sequential(*layers)

        # Final classification layer (kept separate for features() interface)
        self.linear = nn.Linear(hidden_dims[-1], num_classes, bias=bias)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier/He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def features(self, x):
        """
        Extract features before the final classification layer

        This method is used by:
        - Feature Modulation in XAI augmentation
        - Contrastive learning methods (SCR, SSCR)
        - Knowledge distillation

        Args:
            x: Input tensor [B, F] where F is the number of features

        Returns:
            features: Feature tensor [B, H] where H is hidden_dims[-1]
        """
        return self.hidden_layers(x)

    def logits(self, x):
        """
        Apply the final linear layer to get logits

        Args:
            x: Feature tensor [B, H]

        Returns:
            logits: Class logits [B, num_classes]
        """
        return self.linear(x)

    def forward(self, x):
        """
        Full forward pass

        Args:
            x: Input tensor [B, F]

        Returns:
            logits: Class logits [B, num_classes]
        """
        feat = self.features(x)
        logits = self.logits(feat)
        return logits


class DeepMLP(nn.Module):
    """
    Deeper MLP for more complex tabular datasets

    Args:
        input_dim: Number of input features
        hidden_dims: List of hidden layer dimensions (e.g., [256, 128, 64])
        num_classes: Number of output classes
        dropout: Dropout rate (default: 0.3)
        use_batchnorm: Whether to use batch normalization (default: True)
        residual: Whether to use residual connections (default: False)
        bias: Whether to use bias in linear layers (default: True)
    """
    def __init__(self, input_dim, hidden_dims=[256, 128, 64], num_classes=2,
                 dropout=0.3, use_batchnorm=True, residual=False, bias=True):
        super(DeepMLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.use_batchnorm = use_batchnorm
        self.residual = residual

        # Build layers as ModuleList for potential residual connections
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batchnorm else None
        self.dropouts = nn.ModuleList() if dropout > 0 else None

        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            self.layers.append(nn.Linear(prev_dim, hidden_dim, bias=bias))

            if use_batchnorm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

            if dropout > 0 and i < len(hidden_dims) - 1:
                self.dropouts.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        # Final classification layer
        self.linear = nn.Linear(hidden_dims[-1], num_classes, bias=bias)

        # Residual projection layers (if dimensions don't match)
        if residual:
            self.projections = nn.ModuleList()
            prev_dim = input_dim
            for hidden_dim in hidden_dims:
                if prev_dim != hidden_dim:
                    self.projections.append(nn.Linear(prev_dim, hidden_dim, bias=False))
                else:
                    self.projections.append(None)
                prev_dim = hidden_dim

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def features(self, x):
        """Extract features before final classification layer"""
        out = x

        for i, layer in enumerate(self.layers):
            identity = out

            # Linear transformation
            out = layer(out)

            # Batch normalization
            if self.use_batchnorm:
                out = self.batch_norms[i](out)

            # Activation
            out = F.relu(out, inplace=True)

            # Residual connection
            if self.residual and i < len(self.layers) - 1:
                if self.projections[i] is not None:
                    identity = self.projections[i](identity)
                out = out + identity

            # Dropout
            if self.dropouts is not None and i < len(self.dropouts):
                out = self.dropouts[i](out)

        return out

    def logits(self, x):
        """Apply final linear layer"""
        return self.linear(x)

    def forward(self, x):
        """Full forward pass"""
        feat = self.features(x)
        logits = self.logits(feat)
        return logits


# Convenience functions for common configurations
def SimpleMLP(input_dim, num_classes=2):
    """Simple 2-layer MLP for quick experiments"""
    return MLP(input_dim=input_dim, hidden_dims=[128, 64], num_classes=num_classes,
               dropout=0.2, use_batchnorm=True)


def StandardMLP(input_dim, num_classes=2):
    """Standard 3-layer MLP for most tabular datasets"""
    return MLP(input_dim=input_dim, hidden_dims=[256, 128, 64], num_classes=num_classes,
               dropout=0.3, use_batchnorm=True)


def LargeMLP(input_dim, num_classes=2):
    """Large 4-layer MLP for complex datasets"""
    return DeepMLP(input_dim=input_dim, hidden_dims=[512, 256, 128, 64], num_classes=num_classes,
                   dropout=0.3, use_batchnorm=True, residual=True)


def TabularMLP(input_dim, num_classes=2, size='standard'):
    """
    Factory function for creating MLPs for tabular data

    Args:
        input_dim: Number of input features
        num_classes: Number of output classes
        size: Model size - 'simple', 'standard', or 'large'
    """
    if size == 'simple':
        return SimpleMLP(input_dim, num_classes)
    elif size == 'standard':
        return StandardMLP(input_dim, num_classes)
    elif size == 'large':
        return LargeMLP(input_dim, num_classes)
    else:
        raise ValueError(f"Unknown size: {size}. Choose from 'simple', 'standard', 'large'")
