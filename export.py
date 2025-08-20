import argparse
import torch
from model import SmallCNN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="checkpoints/best_model.pt")
    parser.add_argument("--out", default="checkpoints/model_ts.pt")
    args = parser.parse_args()

    device = torch.device("cpu")
    model = SmallCNN(num_classes=10).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()

    example = torch.randn(1, 1, 28, 28)
    traced = torch.jit.trace(model, example)
    traced.save(args.out)
    print(f"Saved TorchScript to {args.out}")

if __name__ == "__main__":
    main()
