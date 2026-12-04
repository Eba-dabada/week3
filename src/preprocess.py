import hashlib
from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

DATA_DIR = Path("data")
DATASET_DIR = DATA_DIR / "EuroSAT_RGB"
URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EXPECTED_SHA256 = "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_data() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATASET_DIR.exists():
        zip_path = DATA_DIR / "EuroSAT_RGB.zip"
        try:
            print("Downloading EuroSAT_RGB.zip (~90 MB)...")
            urllib.request.urlretrieve(URL, zip_path)

            actual_hash = sha256_of(zip_path)
            if EXPECTED_SHA256 and actual_hash != EXPECTED_SHA256:
                raise ValueError(
                    f"SHA-256 mismatch for {zip_path}: expected {EXPECTED_SHA256}, got {actual_hash}"
                )
            print(f"Archive SHA-256: {actual_hash}")

            print("Extracting images...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(path=DATA_DIR)
        finally:
            zip_path.unlink(missing_ok=True)

    return DATASET_DIR


def load_data(dataset_dir: Path) -> pd.DataFrame:
    records = [
        {"filepath": str(img_path), "label": img_path.parent.name}
        for img_path in sorted(dataset_dir.glob("*/*.jpg"))
    ]
    return pd.DataFrame(records)


if __name__ == "__main__":
    df = load_data(fetch_data())

    print(df.head())
    print("\n--- Data Loaded ---")
    print(df.shape)
    print(df["label"].value_counts(normalize=True))