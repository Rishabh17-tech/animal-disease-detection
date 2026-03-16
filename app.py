import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models
import os
desktop_path = os.path.join(os.path.expanduser("~"), "Desktop", "disease_model_full.pth")
device = torch.device("cpu")
checkpoint = torch.load(desktop_path, map_location=device)
class_names = checkpoint["class_names"]
model = models.mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(1280, len(class_names))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])
st.title("Animal Disease Detection")
file = st.file_uploader("Upload image")
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.argmax(output, 1)
    st.success(f"Prediction: {class_names[pred.item()]}")