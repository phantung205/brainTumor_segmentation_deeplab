from PIL import Image
from torchvision.transforms import  Compose,ToTensor,Normalize,Resize

def processor_image(image_path,image_size):
    transform = Compose([
        Resize((image_size, image_size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # read image
    image = Image.open(image_path).convert("RGB")

    input_tensor = transform(image).unsqueeze(0)

    return input_tensor