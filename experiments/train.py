#!/usr/bin/env python
import argparse, os, json
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from experiments.utils import fix_seeds, ensure_dir
from experiments.datasets import DataConfig, prepare_splits, _is_image_file_with_avif
from experiments.models import ModelConfig, build_model
from experiments.onnx_infer_utils import VAL_TRANSFORM

@dataclass
class TrainConfig:
    seed: int = 42
    device: str = "cpu"
    epochs_head: int = 5
    epochs_full: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    save_dir: str = "models"

def plot_curves(train_hist, val_hist, out_png):
    plt.figure()
    plt.plot(train_hist, label="train_acc")
    plt.plot(val_hist, label="val_acc")
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Learning curves")
    ensure_dir(os.path.dirname(out_png))
    plt.savefig(out_png, dpi=150); plt.close()

def save_confusion_matrix_matplotlib(cm, class_names, out_png):
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix"); plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True'); plt.xlabel('Predicted')
    plt.tight_layout()
    ensure_dir(os.path.dirname(out_png))
    plt.savefig(out_png, dpi=150); plt.close()

def train_one(model, train_dl, val_dl, epochs, device, optimizer, scheduler, criterion):
    best_val = -1.0
    train_hist, val_hist = [], []
    best_state = None
    for epoch in range(epochs):
        model.train()
        losses = []
        ys, yh = [], []
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            yh.append(torch.argmax(logits, dim=1).detach().cpu().numpy())
            ys.append(y.detach().cpu().numpy())
        if scheduler is not None:
            scheduler.step()
        train_acc = accuracy_score(np.concatenate(ys), np.concatenate(yh))
        # val
        model.eval()
        with torch.no_grad():
            ys, yh = [], []
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                yh.append(torch.argmax(logits, dim=1).cpu().numpy())
                ys.append(y.cpu().numpy())
            val_acc = accuracy_score(np.concatenate(ys), np.concatenate(yh))
        train_hist.append(train_acc)
        val_hist.append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} | loss={np.mean(losses):.4f} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_hist, val_hist, best_val

def evaluate(model, dl, device):
    model.eval()
    ys, yh = [], []
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            yh.append(torch.argmax(logits, dim=1).cpu().numpy())
            ys.append(y.cpu().numpy())
    y_true = np.concatenate(ys); y_pred = np.concatenate(yh)
    acc = accuracy_score(y_true, y_pred)
    cm  = confusion_matrix(y_true, y_pred)
    return acc, cm

def export_onnx(model, out_path: str, device: str, input_size=(1,3,224,224)):
    model.eval()
    dummy = torch.randn(*input_size, device=device)
    torch.onnx.export(
        model, dummy, out_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12
    )
    print(f"Exported ONNX to {out_path}")

def timm_head_only(mcfg: ModelConfig):
    import timm
    model = timm.create_model(mcfg.name, pretrained=mcfg.pretrained, num_classes=mcfg.num_classes)
    for p in model.parameters(): 
        p.requires_grad = False
    head = getattr(model, "classifier", None) or getattr(model, "fc", None)
    assert head is not None, "Не найден классификатор у модели"
    for p in head.parameters(): 
        p.requires_grad = True
    return model

def copy_classifier(src, dst):
    head_src = getattr(src, "classifier", None) or getattr(src, "fc", None)
    head_dst = getattr(dst, "classifier", None) or getattr(dst, "fc", None)
    head_dst.load_state_dict(head_src.state_dict())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--save_dir", default="models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs_head", type=int, default=5)
    parser.add_argument("--epochs_full", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    fix_seeds(args.seed)

    # 1) сплиты (учтут .avif)
    dcfg = DataConfig(raw_dir=args.raw_dir, processed_dir=args.processed_dir, seed=args.seed)
    classes = prepare_splits(dcfg)
    class_names = sorted(classes)

    # 2) датасеты/даталоадеры
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ])
    val_tf = VAL_TRANSFORM

    train_ds = datasets.ImageFolder(os.path.join(args.processed_dir,"train"),
                                    transform=train_tf, is_valid_file=_is_image_file_with_avif)
    val_ds   = datasets.ImageFolder(os.path.join(args.processed_dir,"val"),
                                    transform=val_tf,   is_valid_file=_is_image_file_with_avif)
    test_ds  = datasets.ImageFolder(os.path.join(args.processed_dir,"test"),
                                    transform=val_tf,   is_valid_file=_is_image_file_with_avif)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_dl  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=2)

    # 3) две модели
    model_names = ["resnet18", "mobilenetv3_small_100"]
    results = []
    best_model, best_name, best_val = None, None, -1.0

    for name in model_names:
        mcfg = ModelConfig(name=name, num_classes=len(class_names), pretrained=True, freeze_stage="partial")

        # head-only
        model = timm_head_only(mcfg).to(args.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs_head)
        model, tr1, vl1, _ = train_one(model, train_dl, val_dl, args.epochs_head, args.device, optimizer, scheduler, criterion)

        # partial unfreeze
        model_full = build_model(mcfg).to(args.device)
        copy_classifier(model, model_full)
        optimizer = AdamW(filter(lambda p: p.requires_grad, model_full.parameters()),
                          lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs_full)
        model_full, tr2, vl2, _ = train_one(model_full, train_dl, val_dl, args.epochs_full, args.device, optimizer, scheduler, criterion)

        # метрики
        val_acc, cm_val   = evaluate(model_full, val_dl, args.device)
        test_acc, cm_test = evaluate(model_full, test_dl, args.device)

        ensure_dir("reports/figures"); ensure_dir("reports/metrics"); ensure_dir(args.save_dir)
        plot_curves(tr1+tr2, vl1+vl2, f"reports/figures/lc_{name}.png")
        save_confusion_matrix_matplotlib(cm_test, class_names, f"reports/figures/confusion_{name}.png")
        torch.save(model_full.state_dict(), os.path.join(args.save_dir, f"{name}.pt"))

        results.append({"model": name, "val_acc": float(val_acc), "test_acc": float(test_acc)})

        if val_acc > best_val:
            best_val, best_model, best_name = val_acc, model_full, name

    # логи и экспорт
    with open("reports/metrics/results.json","w") as f:
        json.dump(results, f, indent=2)

    # сохраняем порядок классов для приложения
    ensure_dir(args.save_dir)
    with open(os.path.join(args.save_dir,"classes.json"),"w") as f:
        json.dump(class_names, f)

    # экспорт ONNX лучшей
    onnx_path = os.path.join(args.save_dir, f"{best_name}.onnx")
    export_onnx(best_model, onnx_path, args.device)

    print("Results:", results)
    print(f"Best: {best_name} (val_acc={best_val:.4f})")
    print(f"Exported ONNX: {onnx_path}")
    print(f"Classes saved to: {os.path.join(args.save_dir,'classes.json')}")

if __name__ == "__main__":
    main()
