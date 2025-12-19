import numpy as np
from PIL import Image
from torchvision import transforms

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
])

def preprocess_image_pil(pil_img: Image.Image):
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return VAL_TRANSFORM(pil_img).unsqueeze(0).numpy()
