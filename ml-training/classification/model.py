"""
DenseNet121 Model for Apple Leaf Disease Classification
"""

import torch
import torch.nn as nn
from torchvision import models


class DenseNet121Classifier(nn.Module):
    """DenseNet121-based classifier for 3-class apple leaf disease classification."""
    
    def __init__(self, num_classes=3, pretrained=True):
        """
        Args:
            num_classes (int): Number of output classes (default: 3)
            pretrained (bool): Whether to use pretrained ImageNet weights
        """
        super(DenseNet121Classifier, self).__init__()
        
        # Load pretrained DenseNet121
        self.model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Get the number of input features for the classifier
        num_features = self.model.classifier.in_features
        
        # Replace the final classification layer
        self.model.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        """Forward pass through the model."""
        return self.model(x)
    
    def get_features(self, x):
        """Extract features before the final classification layer (for Grad-CAM)."""
        # Get the features from the DenseNet before the classifier
        features = self.model.features(x)
        features = nn.functional.relu(features, inplace=True)
        features = nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        return features


def create_model(num_classes=3, pretrained=True, device=None):
    """
    Create and return a DenseNet121 classifier.
    
    Args:
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pretrained weights
        device (torch.device): Device to place the model on
    
    Returns:
        model: The DenseNet121 classifier
    """
    model = DenseNet121Classifier(num_classes=num_classes, pretrained=pretrained)
    
    if device is not None:
        model = model.to(device)
    
    return model


if __name__ == "__main__":
    # Test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TEST] Using device: {device}")
    
    model = create_model(num_classes=3, pretrained=True, device=device)
    
    # Test with dummy input
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)
    
    print(f"[TEST] Input shape: {dummy_input.shape}")
    print(f"[TEST] Output shape: {output.shape}")
    print(f"[TEST] Model parameters: {sum(p.numel() for p in model.parameters()):,}")
