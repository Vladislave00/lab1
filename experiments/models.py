from dataclasses import dataclass
from typing import Literal
import timm
import torch.nn as nn

ModelName = Literal["resnet18", "mobilenetv3_small_100"]

@dataclass
class ModelConfig:
    name: ModelName = "resnet18"
    num_classes: int = 3
    pretrained: bool = True
    freeze_stage: Literal["all", "none", "partial"] = "partial"

def build_model(cfg: ModelConfig) -> nn.Module:
    model = timm.create_model(cfg.name, pretrained=cfg.pretrained, num_classes=cfg.num_classes)

    if cfg.freeze_stage == "partial":
        # размораживаем всё, но потом заморозим ранние слои
        for p in model.parameters(): 
            p.requires_grad = True
        if cfg.name.startswith("resnet"):
            for p in model.conv1.parameters(): p.requires_grad = False
            for p in model.bn1.parameters():   p.requires_grad = False
            for p in model.layer1.parameters(): p.requires_grad = False
            for p in model.layer2.parameters(): p.requires_grad = False
        elif cfg.name.startswith("mobilenetv3"):
            total = len(model.blocks)
            for i, b in enumerate(model.blocks):
                if i < int(total * 0.66):
                    for p in b.parameters(): p.requires_grad = False

    elif cfg.freeze_stage == "all":
        for p in model.parameters(): 
            p.requires_grad = False
        head = getattr(model, "classifier", None) or getattr(model, "fc", None)
        if head is not None:
            for p in head.parameters(): 
                p.requires_grad = True

    return model
