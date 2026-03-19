import torchvision.transforms as transforms

class ContrastiveTransformations:
    def __init__(self,base_transforms, n_views=2):
        self.base_transforms = base_transforms
        self.n_views= n_views
    
    def __call__(self,x):
        return [self.base_transforms(x) for _ in range(self.n_views)]


simclr_transforms = transforms.Compose([
    transforms.RandomResizedCrop(size=96),
    transforms.RandomHorizontalFlip(),

    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
    transforms.RandomGrayscale(p=0.2),

    transforms.GaussianBlur(kernel_size=9),
    transforms.ToTensor(),

    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])