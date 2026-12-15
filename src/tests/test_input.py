import pytest
import torch
from src import train
from src.train import EuroSAT, load_checkpoint
from src.frozen import New_Head
from src.finetune import FineTune
from src.evaluate import build_model
from src.split import get_split_indices

@pytest.mark.parametrize(
    "model_cls,kwargs,image_size",
    [
        (EuroSAT, {"num_classes": 10}, 64),
        (New_Head, {"num_classes": 10, "pretrained": False}, 224),
        (FineTune, {"num_classes": 10, "pretrained": False}, 224),
    ],
)
def test_model_output_shape_and_dtype(model_cls, kwargs, image_size):
    model = model_cls(**kwargs)
    model.eval()
    x = torch.randn(4, 3, image_size, image_size)

    with torch.no_grad():
        out = model(x)

    assert out.shape == (4, 10)
    assert out.dtype == torch.float32

def test_invalid_model_input():
    wrong_model_name = "unknown_model"

    with pytest.raises(ValueError, match="Unsupported model type"):
        build_model(wrong_model_name)



def test_best_model_saved(tmp_path):
    ckpt_path = tmp_path / "best_model.pt"
    rc = train.main(["--out", str(ckpt_path), "--epochs", "2", "--smoke"])

    assert rc == 0
    assert ckpt_path.exists()


def test_loading_checkpoint(tmp_path):
    ckpt_path = tmp_path / "best_model.pt"
    rc = train.main(["--out", str(ckpt_path), "--epochs", "2", "--smoke"])
    assert rc == 0

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = EuroSAT(num_classes=ckpt["num_classes"])
    saved_epoch, best_metrics, best_epoch, history = load_checkpoint(ckpt_path, model)

    assert saved_epoch == best_epoch
    assert best_metrics == min(history["val_losses"])
    for key, expected_tensor in ckpt["model_state_dict"].items():
        torch.testing.assert_close(model.state_dict()[key], expected_tensor)

class FakeDataset:
    def __init__(self, n_per_class=20, num_classes=10):
        self.targets = [c for c in range(num_classes) for _ in range(n_per_class)]

    def __len__(self):
        return len(self.targets)

def test_split_no_overlap():
    dataset = FakeDataset(n_per_class=20, num_classes=10)
    split = get_split_indices(dataset)

    train_set = set(split["train"])
    val_set = set(split["validation"])
    test_set = set(split["test"])

    assert train_set.isdisjoint(val_set)
    assert val_set.isdisjoint(test_set)
    assert train_set.isdisjoint(test_set)

    assert len(train_set) == 120
    assert len(val_set) == 40
    assert len(test_set) == 40

    assert train_set | val_set | test_set == set(range(len(dataset)))