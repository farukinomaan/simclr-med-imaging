import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision.datasets import STL10
from med_dataset import UnlabeledMedicalDataset

# Import the classes we just wrote
from dataset import ContrastiveTransformations, simclr_transforms
from model import SimCLR_Backbone

class SimCLR_Lightning(pl.LightningModule):
    def __init__(self, hidden_dim=128, lr=1e-3, temperature=0.07):
        super().__init__()
        self.save_hyperparameters()
        # Initialize our ResNet + Projection Head
        self.model = SimCLR_Backbone(out_dim=hidden_dim)
        
    def info_nce_loss(self, batch, mode='train'):
        imgs, _ = batch # We completely ignore the labels!
        
        # imgs is a list of 2 tensors (view 1 and view 2). We stack them into a single big batch.
        imgs = torch.cat(imgs, dim=0) 
        
        # Pass all images through the model. We only care about the projection 'z' for the loss.
        _, z = self.model(imgs)
        
        # 1. Calculate cosine similarity between all images in the batch
        cos_sim = F.cosine_similarity(z[:, None, :], z[None, :, :], dim=-1)
        
        # 2. Mask out self-similarity (an image is perfectly similar to itself, we want to ignore that)
        self_mask = torch.eye(cos_sim.shape[0], dtype=torch.bool, device=cos_sim.device)
        cos_sim.masked_fill_(self_mask, -9e15)
        
        # 3. Find the "positive pairs" (view 1 and view 2 of the same original image)
        pos_mask = self_mask.roll(shifts=cos_sim.shape[0]//2, dims=0)
        
        # 4. Calculate the InfoNCE Loss
        cos_sim = cos_sim / self.hparams.temperature
        nll = -cos_sim[pos_mask] + torch.logsumexp(cos_sim, dim=-1)
        loss = nll.mean()
        
        # Log the loss so we can watch it go down
        self.log(f'{mode}_loss', loss)
        return loss

    def training_step(self, batch, batch_idx):
        return self.info_nce_loss(batch, mode='train')

    def configure_optimizers(self):
        # Adam optimizer usually works best out-of-the-box for SimCLR
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

if __name__ == '__main__':
    # 1. Load Custom Medical Data
    print("Preparing Medical dataset...")
    
    # You will create a folder called 'medical_scans' and put your X-rays in there
    dataset = UnlabeledMedicalDataset(
        root_dir='./medical_scans', 
        transform=ContrastiveTransformations(simclr_transforms)
    )
    
    # We lowered num_workers to 2 to prevent Mac file-reading bottlenecks
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2, drop_last=True)

    # 2. Initialize Model
    print("Initializing model...")
    model = SimCLR_Lightning()

    # 3. Train!
    print("Starting training loop...")
    trainer = pl.Trainer(max_epochs=10, accelerator='auto')
    trainer.fit(model, dataloader)