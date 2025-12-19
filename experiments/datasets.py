# experiments/datasets.py
from dataclasses import dataclass
import os, shutil
from sklearn.model_selection import train_test_split
from torchvision import datasets

@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    img_size: int = 224
    val_split: float = 0.2
    test_split: float = 0.1
    seed: int = 42

def _is_image_file_with_avif(path: str) -> bool:
    path = path.lower()
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".avif")
    return path.endswith(exts)

def prepare_splits(cfg: DataConfig):
    # классы = подпапки
    classes = sorted([
        d for d in os.listdir(cfg.raw_dir)
        if os.path.isdir(os.path.join(cfg.raw_dir, d))
    ])

    # читаем весь датасет с учётом .avif
    ds_full = datasets.ImageFolder(cfg.raw_dir, is_valid_file=_is_image_file_with_avif)

    X = list(range(len(ds_full)))
    y = [ds_full[i][1] for i in X]

    # train/val/test разбиение
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=cfg.test_split, stratify=y, random_state=cfg.seed
    )
    val_ratio = cfg.val_split / (1.0 - cfg.test_split)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio, stratify=y_trainval, random_state=cfg.seed
    )

    # создаём папки processed/{train,val,test}/{class}
    for split in ["train", "val", "test"]:
        for c in classes:
            os.makedirs(os.path.join(cfg.processed_dir, split, c), exist_ok=True)

    # копируем выбранные файлы (для маленького датасета это нормально)
    for split, idxs in [("train", X_train), ("val", X_val), ("test", X_test)]:
        for i in idxs:
            src_path, label = ds_full.samples[i]
            cls_name = classes[label]
            dst_path = os.path.join(cfg.processed_dir, split, cls_name, os.path.basename(src_path))
            if not os.path.exists(dst_path):
                shutil.copy2(src_path, dst_path)

    return classes
