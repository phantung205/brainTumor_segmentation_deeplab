import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.transforms import  Compose,ToTensor,Normalize,Resize
import argparse
from src import config
import os
import numpy as np

def get_args():
    parser = argparse.ArgumentParser(description="train deeplab v3")
    parser.add_argument("--path_image","-p",type=str,default="test.png",help="path data image")
    parser.add_argument("--image_size","-i",type=int,default=config.image_size,help="number image size")
    args = parser.parse_args()
    return args

def deploy(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = Compose([
        Resize((args.image_size,args.image_size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_mobilenet_v3_large', pretrained=True)
    model.classifier[4] = torch.nn.Conv2d(
        256,
        len(config.classes),
        kernel_size=1
    )
    checkpoint_path = os.path.join(config.model, "best_cnn.pt")
    checkpoint = torch.load(checkpoint_path)

    model.load_state_dict(checkpoint["model"])

    model.to(device)
    model.eval()

    image_path = args.path_image

    image = Image.open(image_path).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)["out"]

    pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()

    image_np = np.array(
        image.resize((args.image_size, args.image_size))
    )

    overlay = image_np.copy()

    # tumor = class 1
    overlay[pred_mask == 1] = [255, 0, 0]

    # blend
    alpha = 0.5
    result = (image_np * (1 - alpha) + overlay * alpha).astype(np.uint8)


    plt.figure(figsize=(15,6))

    plt.subplot(1,3,1)
    plt.title("Original Image")
    plt.imshow(image_np)
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.title("Prediction Mask")
    plt.imshow(pred_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.title("Tumor Overlay (RED)")
    plt.imshow(result)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    args = get_args()
    deploy(args)

