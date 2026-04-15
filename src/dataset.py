import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import os
from PIL import Image
from torchvision.transforms import Compose,ToTensor,Normalize,Resize

class brain_tumor_dataset(Dataset):
    def __init__(self,root,train=True,transform=None):
        if train:
            mode = "train"
        else:
            mode = "val"

        self.image_dir = os.path.join(root, mode, "images")
        self.mask_dir = os.path.join(root, mode, "masks")

        self.images = sorted(os.listdir(self.image_dir))
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        image_name = self.images[item]

        image_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, image_name)

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask



def brain_tumor_dataset(root,image_size,batch_size):
    train_transform = Compose([
        Resize((image_size,image_size)),
        ToTensor()
    ])

    val_transform = Resize((image_size, image_size))

    train_dataset = brain_tumor_dataset(root=root,train=True,transform=train_transform)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=False
    )

    val_dataset = brain_tumor_dataset(root=root,train=False,transform=val_transform)
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        drop_last=False
    )

    return  train_dataloader,val_dataloader