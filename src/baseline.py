import argparse
import pathlib
import sys
import json
from src.train import get_metrics
from sklearn.metrics import classification_report
from src.split import split_data
import numpy as np

    
def trivial(y_train, shape):
    y_arr = np.asarray(y_train, "int64")
    fill_value = int(np.bincount(y_arr).argmax())
    return np.full(shape, fill_value)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--metrics-out", required=True)
    args = parser.parse_args(argv)

    train_loader, val_loader, _, _, class_names = split_data(data_dir=args.data_dir)

    y_train = np.concatenate([labels.numpy() for _, labels in train_loader])
    y_val = np.concatenate([labels.numpy() for _, labels in val_loader])

    preds_np =  trivial(y_train, y_val.shape)
    raw_metrics = get_metrics(y_val, preds_np)
    per_class_report = classification_report(
        y_val,
        preds_np,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    metrics_payload = {"metrics": raw_metrics, "per_class": per_class_report}

    out_path = pathlib.Path(args.metrics_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_payload, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())