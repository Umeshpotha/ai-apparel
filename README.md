# AI Apparel — Fashion Image Classifier (PyTorch + FastAPI)

An end-to-end deep learning project that trains a CNN on **Fashion-MNIST** (10 apparel classes) and serves predictions via **FastAPI**.

## Features
- PyTorch training pipeline with early stopping & checkpointing
- Auto-download Fashion-MNIST (no manual dataset prep)
- Command-line inference (`infer.py`)
- REST API with FastAPI (`api/app.py`)
- Reproducible (seeded), typed, and documented

## Classes
`T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot`

## Quickstart

### 1) Create environment & install deps
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Train
```bash
python train.py --epochs 5 --batch-size 128 --lr 1e-3 --device auto
```
This will download Fashion-MNIST (if missing) and save `checkpoints/best_model.pt` + `checkpoints/labels.json`.

### 3) Test CLI inference
```bash
python infer.py --image path/to/your_image.png --weights checkpoints/best_model.pt
```

### 4) Run the API
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```
Then POST an image:
```bash
curl -X POST "http://localhost:8000/predict" -F "file=@path/to/image.png"
```

### 5) Export to TorchScript (optional)
```bash
python export.py --weights checkpoints/best_model.pt --out checkpoints/model_ts.pt
```

## Notes
- The project uses **Fashion-MNIST** (28×28 grayscale). Arbitrary images are automatically converted to the expected format.
- For real apparel product photos, you can swap the dataset with your own and adjust transforms in `train.py` and `api/app.py` (commented hints inside).

## Project Tree
```
ai-apparel
├─ api/
│  └─ app.py
├─ checkpoints/
├─ tests/
│  └─ test_smoke.py
├─ export.py
├─ infer.py
├─ model.py
├─ train.py
├─ requirements.txt
└─ README.md
```

---

Made for quick experimentation. Enjoy! 👕👗👟
