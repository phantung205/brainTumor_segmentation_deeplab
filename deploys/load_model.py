import torch
from src import config

def load_model(checkpoint_path):
    # device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # model
    model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_mobilenet_v3_large', pretrained=True)
    model.classifier[4] = torch.nn.Conv2d(
        256,
        len(config.classes),
        kernel_size=1
    )
    checkpoint = torch.load(checkpoint_path,map_location=torch.device("cpu"))

    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    return model ,device

