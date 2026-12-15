"""Class-specific heatmaps for a pretrained Vision Transformer (ViT-B/16).

The main method is gradient-weighted attention rollout (Chefer et al., ICCV 2021).
Two baselines are included for comparison: plain attention rollout
(Abnar and Zuidema, 2020) and Grad-CAM adapted to patch tokens.

Everything is built from PyTorch hooks and tensor operations. No
interpretability library is used.

Example:
    python vit_explain.py --image samples/catdog.png --classes "bull mastiff" "tiger cat"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from timm.data import ImageNetInfo

MODEL_NAME = "vit_base_patch16_224"

WEIGHTS_URL = (
    "https://github.com/huggingface/pytorch-image-models/releases/download/"
    "v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth"
)

INPUT_SIZE = 224
CROP_FRACTION = 0.9
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

METHODS = ("gradient_rollout", "attention_rollout", "gradcam")

METHOD_TITLES = {
    "gradient_rollout": "Gradient rollout",
    "attention_rollout": "Attention rollout",
    "gradcam": "Grad-CAM (tokens)",
}


def pick_device(name: str = "auto") -> torch.device:
    """Return the requested device, or the fastest one available for "auto"."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device: torch.device, weights: str | None = None) -> torch.nn.Module:
    """Build ViT-B/16 and load ImageNet-1k weights.

    The weights are downloaded once (about 330 MB) and cached by PyTorch. The
    hash in the file name is verified on download.

    Fused attention is switched off so that each block computes the softmax
    attention matrix explicitly, which lets a hook observe it. This changes
    how the result is computed, not what it is.
    """
    model = timm.create_model(MODEL_NAME, pretrained=False)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    else:
        state = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL, map_location="cpu", check_hash=True, weights_only=True
        )
    model.load_state_dict(state, strict=True)

    for block in model.blocks:
        block.attn.fused_attn = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model.eval().to(device)


def load_image(path: str | Path) -> tuple[Image.Image, torch.Tensor]:
    """Read an image and prepare the model input.

    Returns the centre square that the model actually sees, at the original
    resolution, together with the normalised 1x3x224x224 tensor made from it.
    """
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = image.size

    side = round(min(width, height) * CROP_FRACTION)
    left = (width - side) // 2
    top = (height - side) // 2
    crop = image.crop((left, top, left + side, top + side))

    resized = crop.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    return crop, to_tensor(resized)


def to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a 224x224 RGB image to a normalised 1x3x224x224 tensor."""
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    pixels = pixels.permute(2, 0, 1)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return ((pixels - mean) / std).unsqueeze(0)


class ActivationRecorder:
    """Collect attention matrices and final-block tokens using forward hooks.

    Use as a context manager so the hooks are always removed, even on errors.

    Attributes:
        attentions: one tensor per block, shaped (batch, heads, tokens, tokens).
        tokens: input to the attention sub-layer of the last block, after its
            LayerNorm, shaped (batch, tokens, channels). Used by Grad-CAM.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.attentions: list[torch.Tensor] = []
        self.tokens: torch.Tensor | None = None
        self._handles: list = []

    def __enter__(self) -> "ActivationRecorder":
        for block in self.model.blocks:
            hook = block.attn.attn_drop.register_forward_hook(self._save_attention)
            self._handles.append(hook)
        last_norm = self.model.blocks[-1].norm1
        self._handles.append(last_norm.register_forward_hook(self._save_tokens))
        return self

    def __exit__(self, *exc_info) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _save_attention(self, module, inputs, output) -> None:
        self.attentions.append(output)

    def _save_tokens(self, module, inputs, output) -> None:
        self.tokens = output


def gradient_rollout(
    attentions: list[torch.Tensor], gradients: list[torch.Tensor]
) -> torch.Tensor:
    """Accumulate class-specific attention relevance through all blocks.

    For each block the attention is multiplied element-wise by the gradient of
    the class logit, negative values are removed and the heads are averaged.
    The result updates a relevance matrix that starts as the identity:

        R <- R + A_bar @ R

    The identity term carries each token's own information through the
    residual connection. The CLS row of R, without the CLS column, is the
    relevance of every image patch.
    """
    tokens = attentions[0].shape[-1]
    relevance = torch.eye(tokens, device=attentions[0].device)
    for attention, gradient in zip(attentions, gradients):
        weighted = (gradient[0] * attention[0]).clamp(min=0).mean(dim=0)
        relevance = relevance + weighted @ relevance
    return relevance[0, 1:]


def attention_rollout(attentions: list[torch.Tensor]) -> torch.Tensor:
    """Plain attention rollout. It does not depend on the target class.

    Each block's head-averaged attention is mixed equally with the identity
    (the residual path), re-normalised, and multiplied into the running product.
    """
    tokens = attentions[0].shape[-1]
    identity = torch.eye(tokens, device=attentions[0].device)
    rollout = identity
    for attention in attentions:
        mixed = 0.5 * attention[0].mean(dim=0) + 0.5 * identity
        mixed = mixed / mixed.sum(dim=-1, keepdim=True)
        rollout = mixed @ rollout
    return rollout[0, 1:]


def token_gradcam(tokens: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    """Grad-CAM on the patch tokens that enter the last attention layer.

    The CLS token is dropped. Channel weights are the gradients averaged over
    patches, and the weighted sum of activations is passed through ReLU.

    The last block's output cannot be used: the classifier reads only the CLS
    token there, so the gradient for every patch token would be zero.
    """
    patch_tokens = tokens[0, 1:]
    weights = gradient[0, 1:].mean(dim=0)
    return (patch_tokens * weights).sum(dim=-1).clamp(min=0)


def to_grid(scores: torch.Tensor) -> np.ndarray:
    """Turn a vector of patch scores into a square map scaled to [0, 1]."""
    side = int(round(scores.numel() ** 0.5))
    grid = scores.detach().float().reshape(side, side).cpu()
    grid = grid - grid.min()
    peak = grid.max()
    if peak > 0:
        grid = grid / peak
    return grid.numpy()


def explain(
    model: torch.nn.Module, x: torch.Tensor, target: int | None = None
) -> dict:
    """Run one forward and backward pass and build all three heatmaps.

    Args:
        model: a model returned by load_model.
        x: a single normalised image, shaped (1, 3, 224, 224).
        target: ImageNet class index to explain. Defaults to the top prediction.

    Returns:
        A dictionary with the target index, its probability and one 14x14
        array in [0, 1] for each name in METHODS.
    """
    device = next(model.parameters()).device
    x = x.to(device).detach().requires_grad_(True)

    with torch.enable_grad(), ActivationRecorder(model) as recorder:
        logits = model(x)
        if target is None:
            target = int(logits.argmax(dim=-1))
        wanted = [*recorder.attentions, recorder.tokens]
        gradients = torch.autograd.grad(logits[0, target], wanted)

    attentions = [attention.detach() for attention in recorder.attentions]
    tokens = recorder.tokens.detach()

    return {
        "target": target,
        "probability": float(logits.detach().softmax(dim=-1)[0, target]),
        "gradient_rollout": to_grid(gradient_rollout(attentions, gradients[:-1])),
        "attention_rollout": to_grid(attention_rollout(attentions)),
        "gradcam": to_grid(token_gradcam(tokens, gradients[-1])),
    }


def overlay(image: Image.Image, grid: np.ndarray, strength: float = 0.65) -> Image.Image:
    """Upsample a patch heatmap bilinearly and blend it onto the image.

    The blend weight grows with relevance, so unimportant regions stay close
    to the original picture and important ones take the colour of the map.
    """
    width, height = image.size
    heat = F.interpolate(
        torch.from_numpy(grid)[None, None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()

    colours = matplotlib.colormaps["turbo"](heat)[..., :3]
    base = np.asarray(image, dtype=np.float32) / 255.0
    alpha = (0.2 + (strength - 0.2) * heat)[..., None]
    blended = (1 - alpha) * base + alpha * colours
    return Image.fromarray((blended * 255).round().astype(np.uint8))


def make_panel(tiles: list[tuple[str, Image.Image]], size: int = 320) -> Image.Image:
    """Place titled images side by side."""
    header = 34
    gap = 8
    width = len(tiles) * size + (len(tiles) - 1) * gap
    panel = Image.new("RGB", (width, size + header), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=16)

    for index, (title, tile) in enumerate(tiles):
        left = index * (size + gap)
        draw.text((left + size / 2, header / 2), title, fill="black", font=font, anchor="mm")
        panel.paste(tile.resize((size, size), Image.Resampling.LANCZOS), (left, header))
    return panel


def resolve_class(value: str, names: list[str]) -> int:
    """Accept a class index or a (partial) ImageNet class name."""
    if value.isdigit():
        index = int(value)
        if index < len(names):
            return index
        raise SystemExit(f"Class index must be between 0 and {len(names) - 1}.")

    query = value.lower().strip()
    synonyms = [[part.strip().lower() for part in name.split(",")] for name in names]
    exact = [i for i, parts in enumerate(synonyms) if query in parts]
    matches = exact or [i for i, name in enumerate(names) if query in name.lower()]

    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"No ImageNet class matches '{value}'.")
    options = "; ".join(f"{i}: {names[i]}" for i in matches[:10])
    raise SystemExit(f"'{value}' is ambiguous. Use an index instead. {options}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show which image regions drive a ViT prediction."
    )
    parser.add_argument("--image", required=True, help="path to the input image")
    parser.add_argument(
        "--classes",
        nargs="+",
        help="class indices or names to explain (default: the top prediction)",
    )
    parser.add_argument("--output", default="outputs", help="output folder")
    parser.add_argument("--weights", help="local weights file, to skip the download")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.image).is_file():
        raise SystemExit(f"Image not found: {args.image}")

    names = ImageNetInfo().label_descriptions()
    requested = [resolve_class(value, names) for value in args.classes or []]

    model = load_model(pick_device(args.device), args.weights)
    crop, x = load_image(args.image)

    with torch.no_grad():
        probabilities = model(x.to(next(model.parameters()).device)).softmax(dim=-1)[0]
    print("Top 5 predictions:")
    for probability, index in zip(*probabilities.topk(5)):
        print(f"  {int(index):4d}  {float(probability):7.2%}  {names[int(index)]}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    for target in requested or [int(probabilities.argmax())]:
        result = explain(model, x, target)
        label = names[target].split(",")[0]
        slug = label.replace(" ", "_").replace("'", "")

        tiles = [("Input", crop)]
        for method in METHODS:
            tiles.append((METHOD_TITLES[method], overlay(crop, result[method])))

        main_path = output / f"{stem}_{slug}_overlay.png"
        panel_path = output / f"{stem}_{slug}_comparison.png"
        overlay(crop, result["gradient_rollout"]).save(main_path)
        make_panel(tiles).save(panel_path)

        print(f"Explained '{label}' (p = {result['probability']:.2%})")
        print(f"  saved {main_path}")
        print(f"  saved {panel_path}")


if __name__ == "__main__":
    main()
