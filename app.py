import io
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from torchvision import transforms

# Импортируем модель из родительской папки (мы настроим это в Docker)
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GoogLeNet

app = FastAPI(title="WikiArt Style Classifier")

# Список классов в том же порядке, что и при обучении (0..14)
CLASSES = [
    "Impressionism", "Realism", "Romanticism", "Expressionism", "Post_Impressionism",
    "Symbolism", "Art_Nouveau", "Baroque", "Abstract_Expressionism", "Northern_Renaissance",
    "Naive_Art_Primitivism", "Cubism", "Rococo", "Color_Field_Painting", "Pop_Art"
]

device = torch.device("cpu") # Микросервис будет работать на CPU
model = None

# Трансформации (те же, что и на валидации)
transform = transforms.Compose([
    transforms.Resize(144),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.on_event("startup")
def load_model():
    global model
    # Путь к весам внутри Docker-контейнера
    WEIGHTS_PATH = "/app/weights/googlenet_best.pth"
    
    model = GoogLeNet(num_classes=len(CLASSES), aux_logits=False)
    
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"Веса не найдены по пути {WEIGHTS_PATH}")
        
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('aux')}
    model.load_state_dict(state_dict, strict=False)
    
    model.to(device)
    model.eval()
    print("Модель успешно загружена и готова к инференсу!")

@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
        
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")
        
    tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        
    top_idx = torch.argmax(probs).item()
    
    # Формируем ответ
    return {
        "predicted_class": CLASSES[top_idx],
        "probabilities": {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
    }