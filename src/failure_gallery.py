import torch
from src.evaluate import build_model, build_eval_transform, MODEL_REGISTRY
from src.split import split_data
import argparse
import pathlib
import sys
import matplotlib.pyplot as plt


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
            "--model",
            choices=list(MODEL_REGISTRY.keys()),
            required=True,
        )
    args = parser.parse_args(argv)

    if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    eval_transform = build_eval_transform(args.model, checkpoint)
    _, val_loader, _, num_classes, split_class_names = split_data(
                data_dir=args.data_dir,
                eval_transform=eval_transform,
            )
    model = build_model(args.model, num_classes=num_classes, )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    _, predict_fn, _ = MODEL_REGISTRY[args.model]

    y_pred, _, y_true = predict_fn(model, val_loader, device)
    y_true = torch.as_tensor(y_true)
    y_pred = torch.as_tensor(y_pred)
    wrong_indices = (y_pred != y_true).nonzero(as_tuple=True)[0]

    norm_mean = checkpoint.get("norm_mean", [0.485, 0.456, 0.406])
    norm_std = checkpoint.get("norm_std", [0.229, 0.224, 0.225])
    mean = torch.tensor(norm_mean).view(3, 1, 1)
    std = torch.tensor(norm_std).view(3, 1, 1)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, idx in zip(axes.flat, wrong_indices[:8]):
        tensor, _ = val_loader.dataset[idx.item()]
        img = (tensor * std + mean).clamp(0, 1)
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(
            f"Pred: {split_class_names[y_pred[idx]]}\n"
            f"True: {split_class_names[y_true[idx]]}"
        )
        ax.axis("off")

    for ax in axes.flat[len(wrong_indices[:8]) :]:
        ax.axis("off")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    return 0

if __name__ == "__main__":
    sys.exit(main())