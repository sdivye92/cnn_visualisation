from typing import Dict, Tuple

import torch
from torch import nn

from .config import DEVICE
from .models import get_visual_layers


def run_inference(
    model: nn.Module,
    input_tensor: torch.Tensor,
    layer_names: list[str] | None = None,
) -> Tuple[int, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    model.eval()
    model = model.to(DEVICE)
    input_tensor = input_tensor.to(DEVICE)

    layers = get_visual_layers(model)
    if layer_names is None:
        layer_names = list(layers.keys())

    activations: Dict[str, torch.Tensor] = {}
    weights: Dict[str, torch.Tensor] = {}
    hooks = []

    def _hook(name):
        def _fn(module, _, output):
            activations[name] = output.detach().cpu()

        return _fn

    for name in layer_names:
        if name in layers:
            hooks.append(layers[name].register_forward_hook(_hook(name)))
            if hasattr(layers[name], "weight"):
                weights[name] = layers[name].weight.detach().cpu()

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).detach().cpu()
        pred_idx = int(torch.argmax(probs, dim=1).item())

    for hook in hooks:
        hook.remove()

    return pred_idx, probs, activations, weights
