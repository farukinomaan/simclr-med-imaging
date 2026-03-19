import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
import os

from model import SimCLR_Backbone
from main import SimCLR_Lightning

class LinearEvaluation(pl.LightningModule):
    # Changed num_classes to 2 (Normal vs Pneumonia)
    def __init__(self, checkpoint_path, num_classes=2, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        print("Loading pre-trained medical model...")
        pretrained_model = SimCLR_Lightning.load_from_checkpoint(checkpoint_path)
        self.backbone = pretrained_model.model.backbone
        
        # FREEZE the backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.classifier = nn.Linear(512, num_classes)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return self.classifier(features)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=-1) == y).float().mean()
        self.log('train_acc', acc, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.classifier.parameters(), lr=self.hparams.lr)

if __name__ == '__main__':
    test_transforms = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    print("Preparing labeled Medical dataset...")
    # Using ImageFolder automatically labels images based on the subfolder names!
    labeled_dataset = ImageFolder(root='./labeled_scans', transform=test_transforms)
    
    # Batch size lowered to 32 since our labeled dataset is small
    dataloader = DataLoader(labeled_dataset, batch_size=32, shuffle=True, num_workers=2)

    
    CHECKPOINT_PATH = "lightning_logs/version_3/checkpoints/epoch=9-step=400.ckpt" 

    try:
        model = LinearEvaluation(checkpoint_path=CHECKPOINT_PATH, num_classes=2)
        trainer = pl.Trainer(max_epochs=10, accelerator='auto')
        print("Starting Medical Evaluation Training...")
        trainer.fit(model, dataloader)
    except Exception as e:
        print(f"\n[ERROR] Could not load checkpoint. Did you update the CHECKPOINT_PATH on line 57?\nError details: {e}")