from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

app = FastAPI()

classes = ["Average", "Bad", "Good"]

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(
        "durian_model.pth",
        map_location="cpu"
    )
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

@app.get("/")
def home():
    return {"status":"Durian AI running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = Image.open(file.file).convert("RGB")

    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1)

    pred = torch.argmax(probs, dim=1).item()

    return {
        "prediction": classes[pred],
        "confidence": round(
            float(probs[0][pred]) * 100,
            2
        )
    }