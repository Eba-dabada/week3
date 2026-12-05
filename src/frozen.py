from torchvision import models
import sys
import torch
import argparse
import pathlib
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights
from src.train import get_metrics, evaluate, get_prediction, save_checkpoint, plot_losses, train_model
from src.split import get_split_indices, split_data
from torchvision.transforms import v2

class New_Head(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        resolved_weight =  ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=resolved_weight)
        for param in self.backbone.parameters():
            param.requires_grad = False
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.backbone.fc.train(mode)
        return self

    def forward(self, x):
        return self.backbone(x)
def get_resnet_transform():
    eval_transform = ResNet18_Weights.DEFAULT.transforms()
    train_transform = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        eval_transform,
    ])
    return train_transform, eval_transform

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, eval_transform = get_resnet_transform()
    train_loader, val_loader, test_loader, num_classes, class_names = split_data(data_dir=args.data_dir, train_transform=train_transform, eval_transform=eval_transform)
    epochs = args.epochs
    if args.smoke:
        epochs = min(epochs, 10)
        smoke_size = min(256, len(train_loader.dataset))
        smoke_subset = Subset(train_loader.dataset, range(smoke_size))
        train_loader = DataLoader(smoke_subset, batch_size= train_loader.batch_size, shuffle=True)
        
    
    model = New_Head(num_classes=num_classes, pretrained=True).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.backbone.fc.parameters(), lr=0.001)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resume_path = out_path.with_name("last_" + out_path.name)

    metadata = {
        "model_type": "frozen_model",
        "backbone": "resnet18",
        "input_size": 224,
        "norm_mean": [0.485, 0.456, 0.406],
        "norm_std": [0.229, 0.224, 0.225],
        "seed": args.seed,
        "num_classes": num_classes,
        "class_names": class_names,    
    }

    train_losses, val_losses, best_epoch, best_val_loss, interrupted = train_model(
        model,
        train_loader,
        val_loader,
        loss_fn,
        optimizer,
        epochs=epochs,
        checkpoint_path=out_path,
        resume_path=resume_path,
        resume=args.resume,
        device=device,
        metadata=metadata,
    )

    if interrupted:
        return 130

    save_checkpoint(
        out_path,
        model,
        optimizer,
        epoch=best_epoch,
        best_metric=best_val_loss,
        history={"train_losses": train_losses, "val_losses": val_losses},
        best_epoch=best_epoch,
        metadata=metadata,
        include_rng=False,
    )
    preds, _, y_true = get_prediction(model, val_loader, device=device)
    val_metrics = get_metrics(y_true.numpy(), preds.numpy())
    print(f"Validation Accuracy: {val_metrics['accuracy']:.4f} | Macro F1: {val_metrics['f1']:.4f}")

    if args.plot and not args.smoke:
        plot_losses(train_losses, val_losses, save_path=out_path.with_suffix(".png"))
    return 0
if __name__ == "__main__":
    sys.exit(main())