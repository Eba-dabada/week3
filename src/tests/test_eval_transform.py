import pytest
import torch
from torchvision.models import ResNet18_Weights
from src.evaluate import build_eval_transform
from src.frozen import get_resnet_transform

@pytest.fixture
def sample_data() -> torch.Tensor:
    gen = torch.Generator().manual_seed(42)
    return torch.randint(0, 256,(3, 64, 80), dtype=torch.uint8, generator=gen)

@pytest.mark.parametrize("model_name", ["frozen", "finetune"])
def test_build_eval_transform(sample_data, model_name):
    transform = ResNet18_Weights.DEFAULT.transforms()
    dummy={ "input_size": 224,
            "norm_mean": [0.485, 0.456, 0.406],
            "norm_std": [0.229, 0.224, 0.225], 
            }
    actual_transform = build_eval_transform(model_name, dummy)
    torch.testing.assert_close(actual_transform(sample_data), transform(sample_data))

def test_frozen_transform_matched(sample_data):
    transform = ResNet18_Weights.DEFAULT.transforms()
    _, eval_transform = get_resnet_transform()

    expected = transform(sample_data)
    actual = eval_transform(sample_data)
    torch.testing.assert_close(actual, expected)