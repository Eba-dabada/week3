import pytest
import torch
from src.frozen import New_Head

def test_unchange():
    model = New_Head(num_classes=10, pretrained=False)
    model.train()
    before = {k: v.detach().clone() for k, v in model.backbone.state_dict().items() if not k.startswith("fc.")}
    before_fc = model.backbone.fc.weight.detach().clone()
    x = torch.randn(4, 3, 224, 224)
    y = torch.randint(0, 10, (4,))

    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss = torch.nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    optimizer.step()
    for k, v in before.items():
        assert torch.equal (v, model.backbone.state_dict()[k])
        assert not torch.equal(before_fc, model.backbone.fc.weight)