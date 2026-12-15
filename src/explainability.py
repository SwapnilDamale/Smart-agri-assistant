from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


def _select_disease_output(model: tf.keras.Model) -> tf.Tensor:
    """Select the disease classification output tensor for single- or multi-task models."""
    model_outputs = model.output
    if not isinstance(model_outputs, (list, tuple)):
        return model_outputs

    output_names = getattr(model, "output_names", None) or []
    for idx, name in enumerate(output_names):
        if "class" in name.lower() or "disease" in name.lower():
            return model_outputs[idx]
    return model_outputs[0]


def _normalize_map(tensor: tf.Tensor) -> tf.Tensor:
    tensor = tf.maximum(tensor, 0)
    max_val = tf.reduce_max(tensor)
    return tf.cond(max_val > 0, lambda: tensor / max_val, lambda: tensor)


def make_gradcam_heatmap(
    model: tf.keras.Model,
    image_batch: np.ndarray,
    class_index: int | None = None,
    feature_layer_name: str = "feature_maps",
    min_activation: float = 0.25,
) -> np.ndarray:
    """Compute a fused LayerCAM + Grad-CAM++ heatmap for sharper lesion localization."""
    target_output = _select_disease_output(model)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(feature_layer_name).output, target_output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index_tensor = tf.argmax(predictions[0], axis=-1)
            class_index = int(tf.reshape(class_index_tensor, []))
        target_score = predictions[:, class_index]

    gradients = tape.gradient(target_score, conv_outputs)
    if gradients is None:
        return np.zeros(conv_outputs.shape[1:3], dtype=np.float32)

    conv_map = tf.cast(conv_outputs[0], tf.float32)
    grads = tf.cast(gradients[0], tf.float32)
    grads_pos = tf.nn.relu(grads)

    # LayerCAM: pixel-wise positive gradient weighting preserves scattered lesion spots
    layercam = _normalize_map(tf.reduce_sum(tf.nn.relu(conv_map) * grads_pos, axis=-1))

    # Grad-CAM++: second/third-order weighting handles multiple lesions better than global mean
    second = tf.square(grads_pos)
    third = second * grads_pos
    global_sum = tf.reduce_sum(conv_map, axis=(0, 1), keepdims=True)
    alphas = second / (2.0 * second + global_sum * third + 1e-7)
    pp_weights = tf.reduce_sum(alphas * grads_pos, axis=(0, 1))
    gradcam_pp = _normalize_map(tf.reduce_sum(conv_map * pp_weights, axis=-1))

    heatmap = _normalize_map(0.6 * layercam + 0.4 * gradcam_pp)
    heatmap_np = heatmap.numpy()

    # Suppress weak background activations so healthy leaf areas stay clean
    if min_activation > 0:
        heatmap_np = np.clip((heatmap_np - min_activation) / (1.0 - min_activation), 0.0, 1.0)
    return heatmap_np.astype(np.float32)


def overlay_heatmap_on_image(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Overlay heatmap using per-pixel alpha so zero-activation areas remain uncolored."""
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    resized_heatmap = cv2.resize(
        heatmap.astype(np.float32),
        (image_rgb.shape[1], image_rgb.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    resized_heatmap = np.clip(resized_heatmap, 0.0, 1.0)

    colored = cv2.applyColorMap(np.uint8(255 * resized_heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    pixel_alpha = (resized_heatmap[..., None] * alpha).astype(np.float32)
    blended = image_rgb.astype(np.float32) * (1.0 - pixel_alpha) + colored.astype(np.float32) * pixel_alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_gradcam_overlay(image_rgb: np.ndarray, heatmap: np.ndarray, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = overlay_heatmap_on_image(image_rgb=image_rgb, heatmap=heatmap)
    cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return output_path
