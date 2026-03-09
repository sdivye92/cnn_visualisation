import math
import contextlib
import io
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import streamlit as st
import torch
from torchinfo import summary as torchinfo_summary

from backend.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_LR,
    MODEL_DIR,
)
from backend.data import (
    denormalize_tensor,
    get_cats_dogs_loaders,
    get_mnist_loaders,
)
from backend.explain import compute_attributions
from backend.infer import run_inference
from backend.models import get_last_conv_layer, get_model, get_resnet_model, get_visual_layers
from backend.train import extract_layer_weights, train_model


st.set_page_config(page_title="CNN Training & Inference UI", layout="wide")


def _ensure_state():
    if "models" not in st.session_state:
        st.session_state.models = {}
    if "histories" not in st.session_state:
        st.session_state.histories = {}
    if "data_cache" not in st.session_state:
        st.session_state.data_cache = {}
    if "last_inference" not in st.session_state:
        st.session_state.last_inference = None
    if "last_resnet_inference" not in st.session_state:
        st.session_state.last_resnet_inference = None


def _get_data(dataset_name, batch_size, image_size, seed):
    cache_key = f"{dataset_name}_{batch_size}_{image_size}_{seed}"
    if cache_key in st.session_state.data_cache:
        return st.session_state.data_cache[cache_key]

    if dataset_name == "MNIST":
        loaders, datasets, class_names, normalization = get_mnist_loaders(
            batch_size=batch_size, seed=seed
        )
    else:
        loaders, datasets, class_names, normalization = get_cats_dogs_loaders(
            batch_size=batch_size, image_size=image_size, seed=seed
        )
    st.session_state.data_cache[cache_key] = (
        loaders,
        datasets,
        class_names,
        normalization,
    )
    return loaders, datasets, class_names, normalization


def _model_path(dataset_choice):
    filename = "mnist_cnn.pt" if dataset_choice == "MNIST" else "cats_dogs_cnn.pt"
    return os.path.join(MODEL_DIR, filename)


def _load_model_if_available(dataset_choice, class_names):
    path = _model_path(dataset_choice)
    if not os.path.exists(path):
        return None
    model_name = "mnist" if dataset_choice == "MNIST" else "cats_dogs"
    model = get_model(model_name, num_classes=len(class_names))
    try:
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        return model
    except Exception as exc:
        st.warning(f"Could not load saved model: {exc}")
        return None


def _tensor_to_image(tensor, mean, std):
    tensor = denormalize_tensor(tensor, mean, std).clamp(0, 1)
    tensor = tensor.detach().cpu()
    if tensor.shape[0] == 1:
        return tensor[0].numpy()
    return tensor.permute(1, 2, 0).numpy()


def _plot_curves(history):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy")
    ax[1].legend()
    st.pyplot(fig)


def _plot_weight_histograms(model):
    weights = extract_layer_weights(model)
    cols = 2
    rows = math.ceil(len(weights) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 4 * rows))
    axes = np.atleast_1d(axes).flatten()
    for idx, (name, tensor) in enumerate(weights):
        axes[idx].hist(tensor.flatten().numpy(), bins=40, color="steelblue", alpha=0.8)
        axes[idx].set_title(name)
    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")
    st.pyplot(fig)


def _plot_feature_maps(tensor, title, max_maps=16):
    if tensor.dim() == 4:
        tensor = tensor[0]
    num_maps = min(tensor.shape[0], max_maps)
    cols = 4
    rows = math.ceil(num_maps / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).flatten()
    for i in range(num_maps):
        axes[i].imshow(tensor[i].detach().cpu(), cmap="viridis")
        axes[i].axis("off")
    for j in range(num_maps, len(axes)):
        axes[j].axis("off")
    fig.suptitle(title)
    st.pyplot(fig)


def _plot_filter_weights(weights, title, max_filters=16):
    if weights.dim() != 4:
        st.info("No filter weights for this layer.")
        return
    num_filters = min(weights.shape[0], max_filters)
    cols = 4
    rows = math.ceil(num_filters / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).flatten()
    for i in range(num_filters):
        filt = weights[i].mean(dim=0).detach().cpu()
        axes[i].imshow(filt, cmap="viridis")
        axes[i].axis("off")
    for j in range(num_filters, len(axes)):
        axes[j].axis("off")
    fig.suptitle(title)
    st.pyplot(fig)


def _array_to_string(array: np.ndarray, full: bool) -> str:
    if full:
        return np.array2string(
            array,
            precision=4,
            separator=", ",
            max_line_width=120,
        )
    return np.array2string(
        array,
        precision=4,
        threshold=40,
        edgeitems=2,
    )


def _array_stats(array: np.ndarray) -> dict:
    array = array.astype(np.float32, copy=False)
    finite = np.isfinite(array)
    stats = {
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
        "inf_count": int(np.isinf(array).sum()),
        "nan_count": int(np.isnan(array).sum()),
    }
    if finite.any():
        stats.update(
            {
                "min": float(array[finite].min()),
                "max": float(array[finite].max()),
                "mean": float(array[finite].mean()),
                "std": float(array[finite].std()),
            }
        )
    return stats


def _plot_value_heatmap(
    array: np.ndarray,
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
):
    array = array.astype(np.float32, copy=False)
    display = array.copy()
    display[~np.isfinite(display)] = np.nan
    finite = np.isfinite(display)

    fig, ax = plt.subplots(figsize=(4, 4))
    if not finite.any():
        ax.set_title(f"{title} (no finite values)")
        ax.axis("off")
        return fig

    if vmin is None:
        vmin = float(np.nanmin(display))
    if vmax is None:
        vmax = float(np.nanmax(display))
    norm = None
    if vmin < 0 < vmax:
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    im = ax.imshow(display, cmap="coolwarm", norm=norm)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.axis("off")
    return fig


def _render_heatmap(array: np.ndarray, title: str):
    fig = _plot_value_heatmap(array, title)
    st.pyplot(fig)
    plt.close(fig)


def _overlay_heatmap_fig(image, heatmap, title):
    fig, ax = plt.subplots(figsize=(3, 3))
    if image.ndim == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)
    ax.imshow(heatmap, cmap="jet", alpha=0.5)
    ax.set_title(title)
    ax.axis("off")
    return fig


_ensure_state()

st.title("CNN Training & Inference UI")

tab_train, tab_infer, tab_explain, tab_resnet_infer, tab_resnet_explain = st.tabs(
    ["Training", "Inference", "Explainability", "Inference (ResNet)", "Explainability (ResNet)"]
)

with tab_train:
    st.subheader("Training")
    dataset_choice = st.selectbox("Dataset", ["MNIST", "Cats vs Dogs"])
    epochs = st.number_input(
        "Epochs", min_value=1, max_value=50, value=DEFAULT_EPOCHS, key="train_epochs"
    )
    batch_size = st.number_input(
        "Batch Size",
        min_value=8,
        max_value=256,
        value=DEFAULT_BATCH_SIZE,
        key="train_batch_size",
    )
    lr = st.number_input(
        "Learning Rate",
        min_value=1e-5,
        max_value=1e-1,
        value=DEFAULT_LR,
        step=1e-4,
        format="%.5f",
        key="train_lr",
    )
    optimizer_name = st.selectbox("Optimizer", ["adam", "sgd"], key="train_optimizer")
    seed = st.number_input(
        "Seed", min_value=1, max_value=9999, value=42, key="train_seed"
    )
    image_size = st.number_input(
        "Image Size (Cats vs Dogs)",
        min_value=64,
        max_value=256,
        value=DEFAULT_IMAGE_SIZE,
        key="train_image_size",
    )

    model_name = "mnist" if dataset_choice == "MNIST" else "cats_dogs"
    arch_model = get_model(
        model_name, num_classes=10 if dataset_choice == "MNIST" else 2
    )
    with st.expander("Model Architecture", expanded=True):
        input_shape = (
            (1, 1, 28, 28)
            if dataset_choice == "MNIST"
            else (1, 3, image_size, image_size)
        )
        buffer = io.StringIO()
        try:
            from torchsummary import summary as torchsummary_summary

            with contextlib.redirect_stdout(buffer):
                torchsummary_summary(
                    arch_model,
                    input_size=input_shape[1:],
                    device="cpu",
                )
            st.code(buffer.getvalue())
        except Exception:
            summary_text = torchinfo_summary(
                arch_model,
                input_size=input_shape,
                device="cpu",
                verbose=0,
                col_names=("input_size", "output_size", "num_params"),
                row_settings=("var_names", "depth"),
            )
            st.code(str(summary_text))

    if st.button("Start Training"):
        with st.spinner("Loading data..."):
            loaders, _, class_names, _ = _get_data(
                "MNIST" if dataset_choice == "MNIST" else "Cats vs Dogs",
                batch_size,
                image_size,
                seed,
            )

        model = get_model(model_name, num_classes=len(class_names))

        progress = st.progress(0)
        metrics_placeholder = st.empty()

        def on_epoch_end(epoch, metrics):
            progress.progress((epoch + 1) / epochs)
            metrics_placeholder.write(
                f"Epoch {epoch + 1}/{epochs} "
                f"train_loss={metrics['train_loss']:.4f} "
                f"train_acc={metrics['train_acc']:.4f} "
                f"val_loss={metrics['val_loss']:.4f} "
                f"val_acc={metrics['val_acc']:.4f}"
            )

        with st.spinner("Training..."):
            model, history = train_model(
                model,
                loaders,
                epochs=epochs,
                lr=lr,
                optimizer_name=optimizer_name,
                on_epoch_end=on_epoch_end,
            )

        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save({"state_dict": model.state_dict()}, _model_path(dataset_choice))

        st.session_state.models[dataset_choice] = model
        st.session_state.histories[dataset_choice] = history

    if dataset_choice in st.session_state.histories:
        st.subheader("Training Curves")
        _plot_curves(st.session_state.histories[dataset_choice])
        st.subheader("Layer-wise Weight Distributions")
        _plot_weight_histograms(st.session_state.models[dataset_choice])

with tab_infer:
    st.subheader("Inference")
    dataset_choice = st.selectbox(
        "Dataset for inference", ["MNIST", "Cats vs Dogs"], key="infer_dataset"
    )
    batch_size = 1
    seed = st.number_input(
        "Seed for test split",
        min_value=1,
        max_value=9999,
        value=42,
        key="infer_seed",
    )
    image_size = st.number_input(
        "Image Size (Cats vs Dogs)",
        min_value=64,
        max_value=256,
        value=DEFAULT_IMAGE_SIZE,
        key="infer_image_size",
    )

    loaders, datasets, class_names, normalization = _get_data(
        "MNIST" if dataset_choice == "MNIST" else "Cats vs Dogs",
        batch_size,
        image_size,
        seed,
    )

    test_set = datasets["test"]
    index = st.slider(
        "Test sample index",
        min_value=0,
        max_value=len(test_set) - 1,
        value=0,
        key="infer_sample_index",
    )
    image_tensor, true_label = test_set[index]

    image = _tensor_to_image(image_tensor, normalization["mean"], normalization["std"])
    st.image(image, caption=f"True label: {class_names[true_label]}")

    if dataset_choice not in st.session_state.models:
        loaded = _load_model_if_available(dataset_choice, class_names)
        if loaded is not None:
            st.session_state.models[dataset_choice] = loaded
            st.success("Loaded saved model for inference.")
        else:
            st.warning("Train the model first in the Training tab.")

    if dataset_choice in st.session_state.models:
        if st.button("Run inference"):
            model = st.session_state.models[dataset_choice]
            pred_idx, probs, activations, weights = run_inference(
                model, image_tensor.unsqueeze(0)
            )
            st.session_state.last_inference = {
                "dataset": dataset_choice,
                "image_tensor": image_tensor,
                "image": image,
                "true_label": true_label,
                "pred_idx": pred_idx,
                "probs": probs,
                "activations": activations,
                "weights": weights,
                "normalization": normalization,
                "class_names": class_names,
                "model": model,
            }

        if (
            st.session_state.last_inference
            and st.session_state.last_inference["dataset"] == dataset_choice
        ):
            info = st.session_state.last_inference
            pred_label = info["class_names"][info["pred_idx"]]
            pred_prob = float(info["probs"][0][info["pred_idx"]])
            col1, col2, col3 = st.columns(3)
            col1.metric("True Label", info["class_names"][info["true_label"]])
            col2.metric("Predicted Label", pred_label)
            col3.metric("Predicted Prob", f"{pred_prob:.3f}")
            with st.expander("Class Probabilities (raw)", expanded=False):
                probs = info["probs"][0].detach().cpu().numpy()
                for idx, name in enumerate(info["class_names"]):
                    st.write(f"{name}: {probs[idx]:.4f}")

            visual_layers = get_visual_layers(info["model"])
            layer_items = list(visual_layers.items())
            conv_layer_names = [
                name
                for name, layer in layer_items
                if isinstance(layer, torch.nn.Conv2d)
            ]
            selected_layer = st.selectbox("Select conv layer", conv_layer_names)

            next_pool_name = None
            if "conv" in selected_layer:
                suffix = selected_layer.replace("conv", "")
                candidate = f"pool{suffix}"
                if candidate in visual_layers:
                    next_pool_name = candidate
            if next_pool_name is None:
                for idx, (name, layer) in enumerate(layer_items):
                    if name == selected_layer:
                        for _, (next_name, next_layer) in enumerate(
                            layer_items[idx + 1 :]
                        ):
                            if isinstance(next_layer, torch.nn.MaxPool2d):
                                next_pool_name = next_name
                                break
                        break

            conv_acts = info["activations"].get(selected_layer)
            conv_weights = info["weights"].get(selected_layer)
            pool_acts = (
                info["activations"].get(next_pool_name) if next_pool_name else None
            )
            if conv_acts is not None:
                conv_acts = conv_acts[0]
            if pool_acts is not None:
                pool_acts = pool_acts[0]

            if conv_acts is None or conv_weights is None:
                st.info("No activations/weights available for this layer.")
            else:
                st.subheader("Filter-wise outputs")
                max_filters = min(conv_acts.shape[0], conv_weights.shape[0], 16)
                st.caption(f"Showing first {max_filters} filters.")
                st.write("Filter Weights | Conv Output | ReLU Output | Pooling Output")

                for filter_idx in range(max_filters):
                    col_w, col_c, col_r, col_p = st.columns(4)

                    weight_matrix = conv_weights[filter_idx]
                    if conv_weights.dim() == 4:
                        if conv_weights.shape[1] > 1:
                            weight_matrix = conv_weights[filter_idx].mean(dim=0)
                        else:
                            weight_matrix = conv_weights[filter_idx, 0]
                    weight_matrix_np = weight_matrix.detach().cpu().numpy()

                    conv_output = conv_acts[filter_idx].detach().cpu().numpy()
                    relu_output = np.maximum(conv_output, 0.0)

                    with col_w:
                        st.table(np.round(weight_matrix_np, 4))
                        _render_heatmap(weight_matrix_np, "Weights heatmap")
                    with col_c:
                        _render_heatmap(conv_output, "Conv output")
                    with col_r:
                        _render_heatmap(relu_output, "ReLU output")
                    with col_p:
                        if pool_acts is not None and filter_idx < pool_acts.shape[0]:
                            pool_map = pool_acts[filter_idx].detach().cpu().numpy()
                            _render_heatmap(pool_map, "Pooling output")
                        else:
                            st.write("N/A")

with tab_explain:
    st.subheader("Explainability")
    if not st.session_state.last_inference:
        st.info("Run inference first in the Inference tab.")
    else:
        info = st.session_state.last_inference
        st.image(info["image"], caption="Input image")
        last_conv_name, _ = get_last_conv_layer(info["model"])
        attributions = compute_attributions(
            info["model"],
            info["image_tensor"].unsqueeze(0),
            info["pred_idx"],
            last_conv_name,
        )

        cols = st.columns(4)
        methods = [
            ("gradcam", "Grad-CAM"),
            ("smoothgrad", "SmoothGrad"),
            ("integrated_gradients", "Integrated Grads"),
            ("lrp", "LRP"),
        ]
        for col, (key, title) in zip(cols, methods):
            heatmap = attributions.get(key)
            if heatmap is not None:
                fig = _overlay_heatmap_fig(info["image"], heatmap, title)
                col.pyplot(fig)
                plt.close(fig)
            else:
                col.warning(f"{title} unavailable for this model.")

# ---------------------------------------------------------------------------
# Inference (ResNet)
# ---------------------------------------------------------------------------

with tab_resnet_infer:
    st.subheader("Inference with ResNet")
    st.caption(
        "Uses a pretrained ResNet-18 backbone (ImageNet weights) with a fine-tuned "
        "classification head for Cats vs Dogs."
    )

    seed_r = st.number_input(
        "Seed for test split", min_value=1, max_value=9999, value=42, key="resnet_seed"
    )
    image_size_r = st.number_input(
        "Image Size",
        min_value=64,
        max_value=256,
        value=DEFAULT_IMAGE_SIZE,
        key="resnet_image_size",
    )

    loaders_r, datasets_r, class_names_r, normalization_r = _get_data(
        "Cats vs Dogs", 1, image_size_r, seed_r
    )

    test_set_r = datasets_r["test"]
    index_r = st.slider(
        "Test sample index",
        min_value=0,
        max_value=len(test_set_r) - 1,
        value=0,
        key="resnet_sample_index",
    )
    image_tensor_r, true_label_r = test_set_r[index_r]
    image_r = _tensor_to_image(
        image_tensor_r, normalization_r["mean"], normalization_r["std"]
    )
    st.image(image_r, caption=f"True label: {class_names_r[true_label_r]}")

    _RESNET_KEY = "resnet_cats_dogs"
    _resnet_path = os.path.join(MODEL_DIR, "resnet_cats_dogs.pt")

    if _RESNET_KEY not in st.session_state.models and os.path.exists(_resnet_path):
        try:
            rmodel = get_resnet_model(num_classes=len(class_names_r))
            ckpt = torch.load(_resnet_path, map_location="cpu")
            rmodel.load_state_dict(ckpt["state_dict"])
            st.session_state.models[_RESNET_KEY] = rmodel
            st.success("Loaded saved ResNet model.")
        except Exception as exc:
            st.warning(f"Could not load saved ResNet model: {exc}")

    if _RESNET_KEY not in st.session_state.models:
        st.info("No fine-tuned ResNet model found. Fine-tune it below to get started.")

    with st.expander(
        "Fine-tune ResNet (transfer learning)",
        expanded=_RESNET_KEY not in st.session_state.models,
    ):
        st.caption(
            "Freezes the pretrained backbone and trains only the classification head."
        )
        ft_col1, ft_col2, ft_col3 = st.columns(3)
        with ft_col1:
            ft_epochs = st.number_input(
                "Epochs", min_value=1, max_value=20, value=3, key="resnet_ft_epochs"
            )
        with ft_col2:
            ft_lr = st.number_input(
                "Learning Rate",
                min_value=1e-5,
                max_value=1e-1,
                value=1e-3,
                step=1e-4,
                format="%.5f",
                key="resnet_ft_lr",
            )
        with ft_col3:
            ft_batch = st.number_input(
                "Batch Size", min_value=8, max_value=128, value=32, key="resnet_ft_batch"
            )

        if st.button("Fine-tune ResNet"):
            rmodel = get_resnet_model(num_classes=len(class_names_r))
            for param in rmodel.parameters():
                param.requires_grad = False
            for param in rmodel.fc.parameters():
                param.requires_grad = True

            ft_loaders, _, _, _ = _get_data(
                "Cats vs Dogs", ft_batch, image_size_r, seed_r
            )

            ft_progress = st.progress(0)
            ft_metrics_ph = st.empty()

            def _on_resnet_epoch(epoch, metrics):
                ft_progress.progress((epoch + 1) / ft_epochs)
                ft_metrics_ph.write(
                    f"Epoch {epoch + 1}/{ft_epochs}  "
                    f"train_loss={metrics['train_loss']:.4f}  "
                    f"train_acc={metrics['train_acc']:.4f}  "
                    f"val_loss={metrics['val_loss']:.4f}  "
                    f"val_acc={metrics['val_acc']:.4f}"
                )

            with st.spinner("Fine-tuning ResNet…"):
                rmodel, _ = train_model(
                    rmodel,
                    ft_loaders,
                    epochs=ft_epochs,
                    lr=ft_lr,
                    on_epoch_end=_on_resnet_epoch,
                )

            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save({"state_dict": rmodel.state_dict()}, _resnet_path)
            st.session_state.models[_RESNET_KEY] = rmodel
            st.success("ResNet fine-tuned and saved!")
            st.rerun()

    if _RESNET_KEY in st.session_state.models:
        if st.button("Run inference", key="resnet_run_infer"):
            rmodel = st.session_state.models[_RESNET_KEY]
            pred_idx_r, probs_r, activations_r, weights_r = run_inference(
                rmodel, image_tensor_r.unsqueeze(0)
            )
            st.session_state.last_resnet_inference = {
                "image_tensor": image_tensor_r,
                "image": image_r,
                "true_label": true_label_r,
                "pred_idx": pred_idx_r,
                "probs": probs_r,
                "activations": activations_r,
                "weights": weights_r,
                "normalization": normalization_r,
                "class_names": class_names_r,
                "model": rmodel,
            }

        if st.session_state.last_resnet_inference:
            info_r = st.session_state.last_resnet_inference
            pred_label_r = info_r["class_names"][info_r["pred_idx"]]
            pred_prob_r = float(info_r["probs"][0][info_r["pred_idx"]])
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("True Label", info_r["class_names"][info_r["true_label"]])
            rc2.metric("Predicted Label", pred_label_r)
            rc3.metric("Predicted Prob", f"{pred_prob_r:.3f}")

            with st.expander("Class Probabilities (raw)", expanded=False):
                probs_np_r = info_r["probs"][0].detach().cpu().numpy()
                for idx_r, name_r in enumerate(info_r["class_names"]):
                    st.write(f"{name_r}: {probs_np_r[idx_r]:.4f}")

            visual_layers_r = get_visual_layers(info_r["model"])
            layer_items_r = list(visual_layers_r.items())
            conv_names_r = [
                n for n, l in layer_items_r if isinstance(l, torch.nn.Conv2d)
            ]
            selected_r = st.selectbox(
                "Select conv layer", conv_names_r, key="resnet_conv_layer"
            )

            next_pool_r = None
            for i_r, (n_r, l_r) in enumerate(layer_items_r):
                if n_r == selected_r:
                    for _, (nn_r, nl_r) in enumerate(layer_items_r[i_r + 1 :]):
                        if isinstance(nl_r, torch.nn.MaxPool2d):
                            next_pool_r = nn_r
                            break
                    break

            conv_acts_r = info_r["activations"].get(selected_r)
            conv_weights_r = info_r["weights"].get(selected_r)
            pool_acts_r = (
                info_r["activations"].get(next_pool_r) if next_pool_r else None
            )
            if conv_acts_r is not None:
                conv_acts_r = conv_acts_r[0]
            if pool_acts_r is not None:
                pool_acts_r = pool_acts_r[0]

            if conv_acts_r is None or conv_weights_r is None:
                st.info("No activations/weights available for this layer.")
            else:
                st.subheader("Filter-wise outputs")
                max_filters_r = min(conv_acts_r.shape[0], conv_weights_r.shape[0], 16)
                st.caption(f"Showing first {max_filters_r} filters.")
                st.write(
                    "Filter Weights | Conv Output | ReLU Output | Pooling Output"
                )

                for fi in range(max_filters_r):
                    cw, cc, cr, cp = st.columns(4)
                    wm = conv_weights_r[fi]
                    if conv_weights_r.dim() == 4:
                        if conv_weights_r.shape[1] > 1:
                            wm = conv_weights_r[fi].mean(dim=0)
                        else:
                            wm = conv_weights_r[fi, 0]
                    wm_np = wm.detach().cpu().numpy()
                    co = conv_acts_r[fi].detach().cpu().numpy()
                    ro = np.maximum(co, 0.0)
                    with cw:
                        st.table(np.round(wm_np, 4))
                        _render_heatmap(wm_np, "Weights heatmap")
                    with cc:
                        _render_heatmap(co, "Conv output")
                    with cr:
                        _render_heatmap(ro, "ReLU output")
                    with cp:
                        if pool_acts_r is not None and fi < pool_acts_r.shape[0]:
                            pm = pool_acts_r[fi].detach().cpu().numpy()
                            _render_heatmap(pm, "Pooling output")
                        else:
                            st.write("N/A")

# ---------------------------------------------------------------------------
# Explainability (ResNet)
# ---------------------------------------------------------------------------

with tab_resnet_explain:
    st.subheader("Explainability with ResNet")
    if not st.session_state.last_resnet_inference:
        st.info("Run inference first in the 'Inference (ResNet)' tab.")
    else:
        info_re = st.session_state.last_resnet_inference
        st.image(info_re["image"], caption="Input image")
        last_conv_re, _ = get_last_conv_layer(info_re["model"])

        with st.spinner("Computing attributions…"):
            attributions_re = compute_attributions(
                info_re["model"],
                info_re["image_tensor"].unsqueeze(0),
                info_re["pred_idx"],
                last_conv_re,
            )

        cols_re = st.columns(4)
        methods_re = [
            ("gradcam", "Grad-CAM"),
            ("smoothgrad", "SmoothGrad"),
            ("integrated_gradients", "Integrated Grads"),
            ("lrp", "LRP"),
        ]
        for col_re, (key_re, title_re) in zip(cols_re, methods_re):
            heatmap_re = attributions_re.get(key_re)
            if heatmap_re is not None:
                fig_re = _overlay_heatmap_fig(info_re["image"], heatmap_re, title_re)
                col_re.pyplot(fig_re)
                plt.close(fig_re)
            else:
                col_re.warning(f"{title_re} unavailable for this model.")