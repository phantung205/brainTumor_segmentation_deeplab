from deploys import processed_image
from src import config
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def predict_image(image_path, model, device):
    # 1. Đọc ảnh gốc
    original_image = Image.open(image_path).convert("RGB")
    original_image = original_image.resize((config.image_size, config.image_size))
    image_np = np.array(original_image)

    # 2. Preprocess cho model
    image_tensor = processed_image.processor_image(image_path,config.image_size).to(device)

    # 3. Predict
    with torch.no_grad():
        output = model(image_tensor)["out"]

    # [1, num_classes, H, W]
    pred_mask = torch.argmax( output,dim=1).squeeze(0).cpu().numpy()

    # 4. Overlay
    overlay = image_np.copy()

    # tumor = class 1
    overlay[pred_mask == 1] = [255, 0, 0]

    alpha = 0.5

    result = (image_np * (1 - alpha)+ overlay * alpha).astype(np.uint8)

    # 5. Tạo ảnh
    original = Image.fromarray(image_np)
    mask = Image.fromarray((pred_mask * 255).astype(np.uint8)).convert("RGB")
    overlay_img = Image.fromarray(result)

    # 6. Ghép 3 ảnh
    width, height = original.size
    margin_top = 40

    merged = Image.new("RGB",(width * 3, height + margin_top),"white")

    merged.paste(original, (0, margin_top))
    merged.paste(mask, (width, margin_top))
    merged.paste(overlay_img, (width * 2, margin_top))

    # 7. Title
    draw = ImageDraw.Draw(merged)
    try:
        font = ImageFont.truetype("arial.ttf",20)
    except:
        font = ImageFont.load_default()

    draw.text((width // 2 - 40, 10),"Original",fill="black",font=font)
    draw.text((width + width // 2 - 25, 10),"Mask",fill="black",font=font)
    draw.text((2 * width + width // 2 - 35, 10),"Overlay",fill="black",font=font)

    return merged

