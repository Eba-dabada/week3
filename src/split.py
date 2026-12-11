import argparse
import json
import pathlib
import sys
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

def get_transform():
    train_transform = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.Resize((64, 64)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = v2.Compose([
        v2.Resize((64, 64)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, eval_transform

def get_split_indices(dataset):
    indices = list(range(len(dataset)))
    labels = dataset.targets    

    train_idx, temp_idx, _, temp_labels = train_test_split(
        indices,
        labels,
        train_size=0.60,
        random_state=42,
        stratify=labels,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=0.50,
        random_state=42,
        stratify=temp_labels,
    )
    return {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx,
    }


def split_data(data_dir="./data", split_indices=None, batch_size=128, train_transform=None, eval_transform=None):
    default_train, default_eval = get_transform()
    if train_transform is None:
        train_transform = default_train
    if eval_transform is None:
        eval_transform = default_eval
    train_base = datasets.EuroSAT(root=data_dir, download=True, transform=train_transform)
    eval_base = datasets.EuroSAT(root=data_dir, download=False, transform=eval_transform)

    indices = split_indices if split_indices is not None else get_split_indices(train_base)
    train_dataset = Subset(train_base, indices["train"])
    val_dataset = Subset(eval_base, indices["validation"])
    test_dataset = Subset(eval_base, indices["test"])


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, persistent_workers=False)

    num_classes = len(train_base.classes)
    class_names = train_base.classes
    return train_loader, val_loader, test_loader, num_classes, class_names


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args(argv)

    base_dataset = datasets.EuroSAT(root=args.data_dir, download=True)
    indices = get_split_indices(base_dataset)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(indices, f)

    print(f"Saved 60/20/20 split indices to {out}")
    print(f"Train: {len(indices['train'])} | Validation: {len(indices['validation'])} | Test: {len(indices['test'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())