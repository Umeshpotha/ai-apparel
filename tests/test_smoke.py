def test_imports():
    import torch, torchvision, fastapi  # noqa: F401

def test_model_forward():
    import torch
    from model import SmallCNN
    m = SmallCNN()
    x = torch.randn(2,1,28,28)
    y = m(x)
    assert y.shape == (2,10)
