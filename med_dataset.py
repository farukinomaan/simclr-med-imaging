import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from dataset import ContrastiveTransformations, simclr_transforms

class UnlabeledMedicalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Grab all standard image files from the folder
        self.image_paths = [
            os.path.join(root_dir, fname) 
            for fname in os.listdir(root_dir) 
            if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image and convert to RGB (SimCLR ResNets expect 3 channels)
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # If an image is corrupted, just load the first one to prevent crashing
            image = Image.open(self.image_paths[0]).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # For self-supervised learning, we don't have labels, so we just return a dummy label '0'
        return image, 0