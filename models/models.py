
import torch
import torch.nn as nn
import timm
from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights,
    efficientnet_v2_s,
    EfficientNet_V2_S_Weights
)

from coral_pytorch.layers import CoralLayer


def get_output_layer(in_features, num_classes, method=None):
    if method is None:
        return nn.Linear(in_features, num_classes)

    elif method == "coral":
        return CoralLayer(in_features, num_classes)

    elif method == "corn":
        return nn.Linear(in_features, num_classes - 1)

    else:
        raise ValueError(f"Invalid method: {method}")


def configure_backbone(model, freeze_backbone, early_layers, late_layers):
    if freeze_backbone == "partial":
        for param in model.parameters():
            param.requires_grad = False

        for param in late_layers.parameters():
            param.requires_grad = True

    elif freeze_backbone is True:
        for param in model.parameters():
            param.requires_grad = False

    elif freeze_backbone is False:
        for param in model.parameters():
            param.requires_grad = True

    else:
        raise ValueError(f"freeze_backbone inválido: {freeze_backbone}")

    object.__setattr__(model, "early_layers", early_layers)
    object.__setattr__(model, "late_layers", late_layers)


def build_convnext_tiny(num_classes=5, freeze_backbone=True, method=None):
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)

    early_layers = model.features[:6]
    late_layers = model.features[6:]

    configure_backbone(
        model, freeze_backbone, early_layers, late_layers
    )

    in_features = model.classifier[-1].in_features

    model.classifier[-1] = get_output_layer(
        in_features, num_classes, method
    )

    object.__setattr__(model, "head", model.classifier[-1])

    return model


def build_dinov2(num_classes=5, freeze_backbone=True, method=None):
    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0
    )

    early_layers = model.blocks[:-2]
    late_layers = model.blocks[-2:]

    configure_backbone(
        model, freeze_backbone, early_layers, late_layers
    )

    in_features = model.num_features

    model.head = get_output_layer(
        in_features, num_classes, method
    )

    return model


def build_vit_tiny(num_classes=5, freeze_backbone=True, method=None):
    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=True,
        num_classes=0
    )

    early_layers = model.blocks[:-2]
    late_layers = model.blocks[-2:]

    configure_backbone(
        model, freeze_backbone, early_layers, late_layers
    )

    in_features = model.num_features

    model.head = get_output_layer(
        in_features, num_classes, method
    )

    return model

def build_efficientnetv2(num_classes=5, freeze_backbone=True, method=None):
    model = efficientnet_v2_s(
        weights=EfficientNet_V2_S_Weights.DEFAULT
    )

    early_layers = model.features[:6]
    late_layers = model.features[6:]

    configure_backbone(
        model, freeze_backbone, early_layers, late_layers
    )

    in_features = model.classifier[-1].in_features

    model.classifier[-1] = get_output_layer(
        in_features, num_classes, method
    )

    object.__setattr__(model, "head", model.classifier[-1])

    return model