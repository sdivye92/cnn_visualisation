import copy
import numpy as np
import torch
from captum.attr import (
    IntegratedGradients,
    LayerAttribution,
    LayerGradCam,
    LRP,
    Saliency,
)

from .config import DEVICE


def _to_heatmap(attr: torch.Tensor) -> np.ndarray:
    attr = attr.detach().cpu()
    if attr.dim() == 4:
        attr = attr[0]
    if attr.dim() == 3:
        attr = attr.abs().sum(dim=0)
    attr = attr.numpy()
    attr = attr - attr.min()
    if attr.max() > 0:
        attr = attr / attr.max()
    return attr


def _smoothgrad(saliency, input_tensor, target_idx: int, nt_samples=20, stdevs=0.2):
    attrs = []
    for _ in range(nt_samples):
        noise = torch.randn_like(input_tensor) * stdevs
        noisy = (input_tensor + noise).detach().requires_grad_(True)
        attrs.append(saliency.attribute(noisy, target=target_idx))
    return torch.stack(attrs, dim=0).mean(dim=0)


def compute_attributions(model, input_tensor, target_idx: int, conv_layer_name: str):
    input_tensor = input_tensor.to(DEVICE)
    results = {}

    try:
        gradcam_model = copy.deepcopy(model).to(DEVICE).eval()
        gradcam_input = input_tensor.detach().clone().requires_grad_(True)
        gradcam_layer = dict(gradcam_model.named_modules()).get(conv_layer_name)
        if gradcam_layer is None:
            raise ValueError(f"Conv layer '{conv_layer_name}' not found in model.")
        gradcam = LayerGradCam(gradcam_model, gradcam_layer)
        gradcam_attr = gradcam.attribute(gradcam_input, target=target_idx)
        gradcam_attr = LayerAttribution.interpolate(
            gradcam_attr, gradcam_input.shape[2:]
        )
        results["gradcam"] = _to_heatmap(gradcam_attr)
    except Exception:
        results["gradcam"] = None

    try:
        saliency_model = copy.deepcopy(model).to(DEVICE).eval()
        saliency_input = input_tensor.detach().clone().requires_grad_(True)
        saliency = Saliency(saliency_model)
        smoothgrad_attr = _smoothgrad(
            saliency, saliency_input, target_idx, nt_samples=20, stdevs=0.2
        )
        results["smoothgrad"] = _to_heatmap(smoothgrad_attr)
    except Exception:
        results["smoothgrad"] = None

    try:
        ig_model = copy.deepcopy(model).to(DEVICE).eval()
        ig_input = input_tensor.detach().clone().requires_grad_(True)
        integrated_gradients = IntegratedGradients(ig_model)
        ig_attr = integrated_gradients.attribute(
            ig_input,
            baselines=torch.zeros_like(ig_input),
            target=target_idx,
            n_steps=200,
        )
        results["integrated_gradients"] = _to_heatmap(ig_attr)
    except Exception:
        results["integrated_gradients"] = None

    try:
        lrp_model = copy.deepcopy(model).to(DEVICE).eval()
        lrp_input = input_tensor.detach().clone().requires_grad_(True)
        lrp = LRP(lrp_model)
        lrp_attr = lrp.attribute(lrp_input, target=target_idx)
        results["lrp"] = _to_heatmap(lrp_attr)
    except Exception:
        results["lrp"] = None

    return results
