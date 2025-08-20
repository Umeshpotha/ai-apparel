from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io, json, torch
from torchvision import transforms
from model import SmallCNN

app = FastAPI(title="AI Apparel — Fashion Classifier")

_model = None
_labels = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model():
    global _model, _labels
    if _model is None:
        try:
            state = torch.load("checkpoints/best_model.pt", map_location=_device)
        except FileNotFoundError as e:
            raise RuntimeError("Missing checkpoints/best_model.pt. Train the model first (see README).")
        _model = SmallCNN(num_classes=10).to(_device)
        _model.load_state_dict(state["model_state"])
        _model.eval()
        with open("checkpoints/labels.json", "r") as f:
            _labels = json.load(f)
    return _model, _labels

def preprocess_bytes(data: bytes):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    tfm = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return tfm(img).unsqueeze(0)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    content = await file.read()
    try:
        x = preprocess_bytes(content).to(_device)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    model, labels = get_model()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        values, indices = torch.topk(probs, k=3)
    result = [{"label": labels[i.item()], "prob": float(values[j].item())} for j, i in enumerate(indices)]
    return JSONResponse({"predictions": result})
