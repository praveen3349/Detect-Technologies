from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import matplotlib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from flask import Flask, render_template_string, request
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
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
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device: torch.device, weights: str | None = None) -> torch.nn.Module:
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
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = image.size

    side = round(min(width, height) * CROP_FRACTION)
    left = (width - side) // 2
    top = (height - side) // 2
    crop = image.crop((left, top, left + side, top + side))

    resized = crop.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    return crop, to_tensor(resized)


def to_tensor(image: Image.Image) -> torch.Tensor:
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    pixels = pixels.permute(2, 0, 1)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return ((pixels - mean) / std).unsqueeze(0)


class ActivationRecorder:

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
    tokens = attentions[0].shape[-1]
    relevance = torch.eye(tokens, device=attentions[0].device)
    for attention, gradient in zip(attentions, gradients):
        weighted = (gradient[0] * attention[0]).clamp(min=0).mean(dim=0)
        relevance = relevance + weighted @ relevance
    return relevance[0, 1:]


def attention_rollout(attentions: list[torch.Tensor]) -> torch.Tensor:
   
    tokens = attentions[0].shape[-1]
    identity = torch.eye(tokens, device=attentions[0].device)
    rollout = identity
    for attention in attentions:
        mixed = 0.5 * attention[0].mean(dim=0) + 0.5 * identity
        mixed = mixed / mixed.sum(dim=-1, keepdim=True)
        rollout = mixed @ rollout
    return rollout[0, 1:]


def token_gradcam(tokens: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    patch_tokens = tokens[0, 1:]
    weights = gradient[0, 1:].mean(dim=0)
    return (patch_tokens * weights).sum(dim=-1).clamp(min=0)


def to_grid(scores: torch.Tensor) -> np.ndarray:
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

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

NAMES = ImageNetInfo().label_descriptions()
MODEL = load_model(pick_device(), os.environ.get("VIT_WEIGHTS"))
DEVICE = next(MODEL.parameters()).device

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ViT heatmap</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: rgb(246, 247, 249); color: rgb(30, 34, 40); }
  main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }
  h1 { margin: 0 0 4px; font-size: 1.6rem; }
  p.lead { margin: 0 0 20px; color: rgb(95, 103, 114); }
  form, .card { background: white; border: 1px solid rgb(222, 226, 232); border-radius: 10px; padding: 16px; margin-bottom: 20px; }
  label { display: block; font-weight: 600; margin: 12px 0 4px; }
  input[type=text] { width: 100%; max-width: 360px; padding: 8px; border: 1px solid rgb(190, 196, 205); border-radius: 6px; box-sizing: border-box; }
  button { margin-top: 16px; padding: 10px 20px; border: 0; border-radius: 6px; background: rgb(0, 114, 178); color: white; font-size: 1rem; cursor: pointer; }
  img { max-width: 100%; height: auto; border-radius: 6px; }
  table { border-collapse: collapse; }
  td, th { padding: 4px 14px 4px 0; text-align: left; }
  .error { color: rgb(180, 30, 30); font-weight: 600; }
  .note { color: rgb(95, 103, 114); font-size: 0.9rem; }
</style>
</head>
<body>
<main>
  <h1>Which parts of the image did the model use?</h1>
  <p class="lead">Upload a photo. A Vision Transformer (ViT-B/16) classifies it and the page shows the regions that supported the prediction.</p>

  <form method="post" enctype="multipart/form-data">
    <label for="photo">Photo</label>
    <input id="photo" type="file" name="photo" accept="image/*" required>
    <label for="target">Class to explain (optional)</label>
    <input id="target" type="text" name="target" placeholder="blank = top prediction, or e.g. tiger cat" value="{{ target }}">
    <button type="submit">Show heatmap</button>
  </form>

  {% if error %}<p class="error">{{ error }}</p>{% endif %}

  {% if result %}
  <div class="card">
    <h2>Explaining: {{ result.label }} ({{ result.probability }})</h2>
    <img src="data:image/png;base64,{{ result.main }}" alt="Heatmap overlay" style="max-width: 520px">
    <p class="note">Red and yellow regions pushed the model towards this class most. Blue regions mattered least.</p>
  </div>

  <div class="card">
    <h2>Comparison with other methods</h2>
    <img src="data:image/png;base64,{{ result.panel }}" alt="Method comparison">
  </div>

  <div class="card">
    <h2>Top predictions</h2>
    <table>
      {% for name, p in result.top %}<tr><td>{{ name }}</td><td>{{ p }}</td></tr>{% endfor %}
    </table>
  </div>
  {% endif %}
</main>
</body>
</html>
"""


def encode(image: Image.Image) -> str:
    
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def find_class(text: str) -> int | None:
    
    text = text.strip().lower()
    if text.isdigit():
        return int(text) if int(text) < len(NAMES) else None
    exact = [i for i, name in enumerate(NAMES) if text in [p.strip().lower() for p in name.split(",")]]
    partial = [i for i, name in enumerate(NAMES) if text in name.lower()]
    matches = exact or partial
    return matches[0] if matches else None


def run(upload, target_text: str) -> dict:
    
    path = io.BytesIO(upload.read())
    crop, x = load_image(path)

    with torch.no_grad():
        probabilities = MODEL(x.to(DEVICE)).softmax(dim=-1)[0]
    top = [(NAMES[int(i)].split(",")[0], f"{float(p):.1%}") for p, i in zip(*probabilities.topk(5))]

    target = int(probabilities.argmax())
    if target_text.strip():
        chosen = find_class(target_text)
        if chosen is None:
            raise ValueError(f"No ImageNet class matches '{target_text}'.")
        target = chosen

    result = explain(MODEL, x, target)
    tiles = [("Input", crop)] + [(METHOD_TITLES[m], overlay(crop, result[m])) for m in METHODS]
    return {
        "label": NAMES[target].split(",")[0],
        "probability": f"{float(probabilities[target]):.1%}",
        "main": encode(overlay(crop, result["gradient_rollout"])),
        "panel": encode(make_panel(tiles)),
        "top": top,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, target = None, None, ""
    if request.method == "POST":
        upload = request.files.get("photo")
        target = request.form.get("target", "")
        try:
            if upload is None or upload.filename == "":
                raise ValueError("Please choose an image file.")
            result = run(upload, target)
        except UnidentifiedImageError:
            error = "That file could not be read as an image."
        except ValueError as problem:
            error = str(problem)
    return render_template_string(PAGE, result=result, error=error, target=target)


@app.errorhandler(413)
def too_large(_):
    return render_template_string(PAGE, result=None, error="Image is larger than 15 MB.", target=""), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
