import torch
from torch.utils.data import Dataset,DataLoader
import os
from PIL import Image
from torchvision.transforms import Compose,ToTensor,Normalize,Resize
from src import config
import numpy as np
from torchvision.transforms import InterpolationMode

class brain_tumor_dataset(Dataset):
    def __init__(self,root,train=True,transform=None,target_transform=None):
        self.classes = config.classes

        if train:
            mode = "train"
        else:
            mode = "val"

        self.image_dir = os.path.join(root, mode, "images")
        self.mask_dir = os.path.join(root, mode, "masks")

        self.images = sorted(os.listdir(self.image_dir))
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        image_name = self.images[item]

        image_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, image_name)

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            mask = self.target_transform(mask)

        mask = torch.as_tensor(
            np.array(mask),
            dtype=torch.long
        )
        mask[mask == 255] = 1

        return image, mask



def brain_tumor_dataloader(root,image_size,batch_size):
    transform = Compose([
        Resize((image_size,image_size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    target_transform = Resize((image_size,image_size),interpolation=InterpolationMode.NEAREST)


    train_dataset = brain_tumor_dataset(root=root,train=True,transform=transform,target_transform=target_transform)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False
    )

    val_dataset = brain_tumor_dataset(root=root,train=False,transform=transform,target_transform=target_transform)
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    return  train_dataloader,val_dataloader