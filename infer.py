import argparse
import json
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torchvision import transforms

from model import SmallCNN

def load_labels(path: Path) -> List[str]:
    return json.loads(Path(path).read_text())

def preprocess(img: Image.Image):
    tfm = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return tfm(img).unsqueeze(0)

@torch.no_grad()
def predict(image_path: str, weights_path: str, labels_path: str, device_str: str = "cpu", topk: int = 3):
    device = torch.device(device_str)
    model = SmallCNN(num_classes=10).to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()

    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    values, indices = torch.topk(probs, k=topk)
    labels = load_labels(labels_path)
    return [(labels[i.item()], values[j].item()) for j, i in enumerate(indices)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--weights", default="checkpoints/best_model.pt")
    parser.add_argument("--labels", default="checkpoints/labels.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    preds = predict(args.image, args.weights, args.labels, device_str=args.device, topk=3)
    for label, prob in preds:
        print(f"{label}: {prob:.4f}")

if __name__ == "__main__":
    main()
