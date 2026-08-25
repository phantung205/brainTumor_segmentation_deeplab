from deploys import inference

def predict_image(image_path,model,device):
    image_result = inference.predict_image(image_path,model,device)
    return image_result