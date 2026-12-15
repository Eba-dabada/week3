import argparse
import json
from pathlib import Path
import sys
import torch
from torchvision.transforms import v2
from src.train import EuroSAT, get_metrics as get_train_metrics, get_prediction as get_train_prediction
from src.frozen import New_Head, get_metrics as get_frozen_metrics, get_prediction as get_frozen_prediction
from src.finetune import FineTune, get_metrics as get_finetune_metrics, get_prediction as get_finetune_prediction
from src.split import split_data
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from torchvision.models import ResNet18_Weights

def build_model(model_name: str, num_classes: int = 10) -> torch.nn.Module:
    if model_name == "eurosat":
        return EuroSAT(
            in_channels=3,
            out_channels=16,
            image_size=64,
            num_classes=num_classes,
            hidden_size=128,
            dropout_rate=0.3,
        )
    if model_name == "frozen":
        return New_Head(num_classes=10, pretrained=False)
    if model_name == "finetune":
        return FineTune(num_classes=10, pretrained=False)
    raise ValueError(f"Unsupported model type: {model_name}")


MODEL_REGISTRY = {
    "eurosat": (EuroSAT, get_train_prediction, get_train_metrics),
    "frozen": (New_Head, get_frozen_prediction, get_frozen_metrics),
    "finetune": (FineTune, get_finetune_prediction, get_finetune_metrics),
}
def build_eval_transform(model_name: str, checkpoint: dict)->  torch.nn.Module:
    # if model_name in ("frozen", "finetune"):
    #     return ResNet18_Weights.DEFAULT.transforms()
    input_size = checkpoint["input_size"]
    size = (input_size, input_size) if isinstance(input_size, int) else tuple(input_size)
    return v2.Compose([
        v2.Resize(size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=checkpoint["norm_mean"], std=checkpoint["norm_std"]),
    ])

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--cm-out", default=None)
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY.keys()),
        required=True,
    )
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print("Checkpoint keys:", list(checkpoint.keys()))

    eval_transform = build_eval_transform(args.model, checkpoint)
    _, val_loader, test_loader, num_classes, split_class_names = split_data(
        data_dir=args.data_dir,
        eval_transform=eval_transform,
    )

    model = build_model(args.model, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, predict_fn, metrics_fn = MODEL_REGISTRY[args.model]
    loader = val_loader if args.split == "val" else test_loader
    class_names = checkpoint.get("class_names", split_class_names)

    preds, probs, y_true = predict_fn(
        model,
        loader,
        device="cpu",
    )
    y_true_np = y_true.numpy()
    preds_np = preds.numpy()

    raw_metrics = metrics_fn(y_true_np, preds_np)
    per_class_report = classification_report(
        y_true_np,
        preds_np,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics_payload = {
        "metrics": raw_metrics,
        "per_class": per_class_report,
    }

    out_path = Path(args.metrics_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_payload, indent=2))

    cm_path = Path(args.cm_out) if args.cm_out else out_path.with_suffix(".png")
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true_np, preds_np)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(xticks_rotation=45)
    disp.figure_.savefig(cm_path, bbox_inches="tight")
    plt.close(disp.figure_)
    return 0


if __name__ == "__main__":
    sys.exit(main())