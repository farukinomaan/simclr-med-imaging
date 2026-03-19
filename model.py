import torch
import torch.nn as nn
import torchvision.models as models

class SimCLR_Backbone(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        
        # 1. Load a standard ResNet-18
        # We set weights=None because we want to train it from scratch using our SSL method.
        # (For the final Siemens project, you can easily change this to resnet50)
        self.backbone = models.resnet18(weights=None)
        
        # 2. Find out the size of the features coming out of the ResNet
        # For ResNet-18, this is 512. For ResNet-50, it would be 2048.
        backbone_out_dim = self.backbone.fc.in_features
        
        # 3. Remove the classification head
        # nn.Identity() just passes the data through without changing it
        self.backbone.fc = nn.Identity()
        
        # 4. Create the Projection Head
        # A simple 2-layer network with a ReLU activation in the middle
        self.projection_head = nn.Sequential(
            nn.Linear(backbone_out_dim, backbone_out_dim),
            nn.ReLU(),
            nn.Linear(backbone_out_dim, out_dim)
        )

    def forward(self, x):
        # Pass image through the ResNet to get the core features (h)
        features = self.backbone(x)
        
        # Pass the features through the projection head to get the projection (z)
        z = self.projection_head(features)
        
        # We return both. 'z' is used right now for the NT-Xent loss.
        # 'features' is what we will use later when evaluating the model.
        return features, z