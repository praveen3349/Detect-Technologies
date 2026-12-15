"""Quantitative and sanity checks for the heatmaps made by vit_explain.py.

Five checks are run, in this order:

1. implementation   the hooks and gradients are numerically correct
2. faithfulness     deletion and insertion curves against a random ranking
3. localisation     heat lands on the requested object in a 2x2 image grid
4. class            the map changes when the target class changes
5. randomisation    the map changes when the model weights are destroyed

Examples:
    python validate.py                    full run on 100 images
    python validate.py --num-images 20    faster, noisier run

Sample images (one per ImageNet class) are downloaded on the first run.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from timm.data import ImageNetInfo
from torchvision.transforms.functional import gaussian_blur

from vit_explain import (
    INPUT_SIZE,
    METHOD_TITLES,
    METHODS,
    ActivationRecorder,
    explain,
    load_image,
    load_model,
    make_panel,
    overlay,
    pick_device,
    to_tensor,
)

IMAGE_SOURCE = (
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/"
    "bc69043e2862758a1906c6a24a792bb28c6bb2ff/"
)

PATCH = 16
GRID = INPUT_SIZE // PATCH
STEPS = 14

COLOURS = {
    "gradient_rollout": (0.0, 0.447, 0.698),
    "attention_rollout": (0.902, 0.624, 0.0),
    "gradcam": (0.0, 0.620, 0.451),
    "random": (0.467, 0.467, 0.467),
}
TITLES = {**METHOD_TITLES, "random": "Random ranking"}


def download_images(folder: Path, count: int) -> list[Path]:
    """Fetch an evenly spaced subset of the sample images, skipping cached ones."""
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(IMAGE_SOURCE + "gallery.md", timeout=60) as response:
        listing = response.read().decode("utf-8")
    names = re.findall(r"\((n\d{8}_[^()]*(?:\([^()]*\))?[^()]*\.JPEG)\)", listing)
    if len(names) < count:
        raise SystemExit(f"Only {len(names)} sample images are available.")

    paths = []
    for name in names[:: len(names) // count][:count]:
        path = folder / name
        if not path.exists():
            url = IMAGE_SOURCE + urllib.request.quote(name)
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths


def mean_and_interval(values, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap confidence interval."""
    values = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    picks = generator.integers(0, len(values), size=(5000, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman rank correlation of two maps. A constant map counts as zero."""
    if np.ptp(first) == 0 or np.ptp(second) == 0:
        return 0.0
    return float(spearmanr(first.ravel(), second.ravel()).statistic)


def check_implementation(model, x) -> dict:
    """Confirm that the hooked tensors and their gradients can be trusted."""
    device = next(model.parameters()).device
    x = x.to(device)

    for block in model.blocks:
        block.attn.fused_attn = True
    with torch.no_grad():
        fused = model(x)
    for block in model.blocks:
        block.attn.fused_attn = False

    captured = {}
    last = model.blocks[-1].attn
    handle = last.register_forward_pre_hook(
        lambda module, inputs: captured.update(tokens=inputs[0].detach())
    )
    x = x.detach().requires_grad_(True)
    with ActivationRecorder(model) as recorder:
        logits = model(x)
        target = int(logits.argmax())
        attention = recorder.attentions[-1]
        gradient = torch.autograd.grad(logits[0, target], attention)[0]
    handle.remove()

    with torch.no_grad():
        tokens = captured["tokens"]
        batch, length, channels = tokens.shape
        qkv = last.qkv(tokens).reshape(batch, length, 3, last.num_heads, -1)
        query, key, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query, key = last.q_norm(query), last.k_norm(key)
        manual = (query * last.scale @ key.transpose(-2, -1)).softmax(dim=-1)

        direction = gradient / gradient.norm()
        step = 0.05

        def shifted_logit(amount: float) -> float:
            hook = last.attn_drop.register_forward_hook(
                lambda module, inputs, output: output + amount * direction
            )
            value = float(model(x)[0, target])
            hook.remove()
            return value

        numeric = (shifted_logit(step) - shifted_logit(-step)) / (2 * step)
        analytic = float((gradient * direction).sum())

    return {
        "logit_difference_fused_vs_hooked": float((logits.detach() - fused).abs().max()),
        "attention_row_sum_error": max(
            float((a.detach().sum(dim=-1) - 1).abs().max()) for a in recorder.attentions
        ),
        "attention_vs_manual_recomputation": float(
            (attention.detach() - manual).abs().max()
        ),
        "gradient_vs_finite_difference_relative": abs(numeric - analytic)
        / abs(analytic),
    }


def implementation_passed(result: dict) -> bool:
    return (
        result["logit_difference_fused_vs_hooked"] < 1e-3
        and result["attention_row_sum_error"] < 1e-4
        and result["attention_vs_manual_recomputation"] < 1e-5
        and result["gradient_vs_finite_difference_relative"] < 0.05
    )


def perturbation_curve(model, start, end, order, target) -> np.ndarray:
    """Copy patches from `end` into `start` in ranked order and track p(target).

    Returns the probability at STEPS + 1 evenly spaced points, from no patches
    copied to all patches copied.
    """
    counts = np.linspace(0, GRID * GRID, STEPS + 1).round().astype(int)
    batch = []
    for count in counts:
        mask = torch.zeros(GRID * GRID, device=start.device)
        mask[order[:count]] = 1
        mask = mask.view(1, 1, GRID, GRID)
        mask = F.interpolate(mask, scale_factor=PATCH, mode="nearest")
        batch.append(start * (1 - mask) + end * mask)

    with torch.no_grad():
        probabilities = model(torch.cat(batch)).softmax(dim=-1)[:, target]
    return probabilities.cpu().numpy()


def area_under(curve: np.ndarray) -> float:
    return float((curve[:-1] + curve[1:]).sum() / (2 * (len(curve) - 1)))


def check_faithfulness(model, paths, output: Path) -> dict:
    """Deletion and insertion tests.

    Deletion greys out the most relevant patches first, so a good map makes the
    probability fall quickly (low area). Insertion reveals the most relevant
    patches first on a blurred copy, so a good map makes it rise quickly (high
    area).
    """
    device = next(model.parameters()).device
    generator = np.random.default_rng(0)
    names = (*METHODS, "random")
    curves = {kind: {n: [] for n in names} for kind in ("deletion", "insertion")}

    for number, path in enumerate(paths, 1):
        x = load_image(path)[1].to(device)
        result = explain(model, x)
        blurred = gaussian_blur(x, kernel_size=[51, 51], sigma=[10.0, 10.0])
        grey = torch.zeros_like(x)

        for name in names:
            if name == "random":
                scores = generator.random(GRID * GRID)
            else:
                scores = result[name].ravel()
            ties = generator.random(GRID * GRID)
            order = torch.from_numpy(np.lexsort((ties, -scores))).to(device)

            curves["deletion"][name].append(
                perturbation_curve(model, x, grey, order, result["target"])
            )
            curves["insertion"][name].append(
                perturbation_curve(model, blurred, x, order, result["target"])
            )

        if number % 10 == 0 or number == len(paths):
            print(f"  faithfulness: {number}/{len(paths)} images", flush=True)

    areas = {
        kind: {n: np.array([area_under(c) for c in curves[kind][n]]) for n in names}
        for kind in curves
    }
    summary = {"images": len(paths)}
    for kind, sign in (("deletion", -1), ("insertion", 1)):
        summary[kind] = {n: mean_and_interval(areas[kind][n]) for n in names}
        summary[f"{kind}_gradient_rollout_advantage"] = {
            n: mean_and_interval(
                sign * (areas[kind]["gradient_rollout"] - areas[kind][n])
            )
            for n in names
            if n != "gradient_rollout"
        }

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    fraction = np.linspace(0, 100, STEPS + 1)
    labels = (("deletion", "Deletion (lower is better)", "removed"),
              ("insertion", "Insertion (higher is better)", "revealed"))
    for axis, (kind, title, verb) in zip(axes, labels):
        for name in names:
            axis.plot(
                fraction,
                np.mean(curves[kind][name], axis=0),
                color=COLOURS[name],
                linestyle="--" if name == "random" else "-",
                linewidth=2,
                label=f"{TITLES[name]} (AUC {areas[kind][name].mean():.3f})",
            )
        axis.set_title(title)
        axis.set_xlabel(f"Patches {verb} (%)")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Probability of predicted class")
    figure.tight_layout()
    figure.savefig(output / "deletion_insertion.png", dpi=150)
    plt.close(figure)
    return summary


def build_mosaics(model, paths, limit: int) -> list[tuple[Image.Image, list[int]]]:
    """Make 2x2 grids from images the model classifies with confidence."""
    device = next(model.parameters()).device
    confident = []
    for path in paths:
        crop, x = load_image(path)
        with torch.no_grad():
            probability, index = model(x.to(device)).softmax(dim=-1)[0].max(dim=0)
        if probability > 0.5:
            confident.append((crop, int(index)))

    order = np.random.default_rng(0).permutation(len(confident))
    mosaics, group = [], []
    for position in order:
        crop, label = confident[position]
        if label in [other for _, other in group]:
            continue
        group.append((crop, label))
        if len(group) == 4:
            canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))
            half = INPUT_SIZE // 2
            for slot, (tile, _) in enumerate(group):
                tile = tile.resize((half, half), Image.Resampling.BICUBIC)
                canvas.paste(tile, ((slot % 2) * half, (slot // 2) * half))
            mosaics.append((canvas, [label for _, label in group]))
            group = []
        if len(mosaics) == limit:
            break
    return mosaics


def check_localisation(model, paths, output: Path) -> dict:
    """Ask for each object in a 2x2 grid and measure where the heat goes.

    The correct quadrant is known by construction, so no annotations are
    needed. A map that ignores the class scores 25% on average.
    """
    mosaics = build_mosaics(model, paths, limit=25)
    if not mosaics:
        raise SystemExit("Not enough confident images to build a grid.")

    share = {name: [] for name in METHODS}
    hits = {name: [] for name in METHODS}
    half = GRID // 2

    for number, (canvas, labels) in enumerate(mosaics):
        x = to_tensor(canvas)
        example = [("Input grid", canvas)]
        for slot, label in enumerate(labels):
            result = explain(model, x, label)
            row, column = slot // 2, slot % 2
            for name in METHODS:
                grid = result[name]
                inside = grid[row * half:(row + 1) * half,
                              column * half:(column + 1) * half]
                total = grid.sum()
                share[name].append(inside.sum() / total if total > 0 else 0.0)
                hits[name].append(float(total > 0 and inside.max() == grid.max()))
            if number == 0:
                title = ImageNetInfo().label_descriptions()[label].split(",")[0]
                example.append((title, overlay(canvas, result["gradient_rollout"])))
        if number == 0:
            make_panel(example).save(output / "grid_example.png")

    return {
        "grids": len(mosaics),
        "targets": 4 * len(mosaics),
        "chance": 0.25,
        "heat_in_target_quadrant": {n: mean_and_interval(share[n]) for n in METHODS},
        "peak_in_target_quadrant": {n: mean_and_interval(hits[n]) for n in METHODS},
    }


def check_class_sensitivity(model, image: Path) -> dict:
    """Compare the maps for two different classes present in one picture."""
    x = load_image(image)[1]
    dog = explain(model, x, 243)
    cat = explain(model, x, 282)
    return {
        "image": image.name,
        "classes": ["bull mastiff", "tiger cat"],
        "spearman_between_class_maps": {
            n: similarity(dog[n], cat[n]) for n in METHODS
        },
    }


def reinitialise(module: torch.nn.Module) -> None:
    """Replace every parameter in a module with a fresh random initialisation."""
    for child in module.modules():
        for name, parameter in child.named_parameters(recurse=False):
            if isinstance(child, torch.nn.LayerNorm):
                value = 1.0 if name == "weight" else 0.0
                torch.nn.init.constant_(parameter, value)
            elif parameter.dim() > 1:
                torch.nn.init.trunc_normal_(parameter, std=0.02)
            else:
                torch.nn.init.zeros_(parameter)


def check_randomisation(model, paths, output: Path) -> dict:
    """Cascading model randomisation test (Adebayo et al., 2018).

    Layers are destroyed one after another from the classifier down to the
    input, and each new map is compared with the original. A method that
    explains the trained model must end up unrelated to where it started.
    """
    torch.manual_seed(0)
    device = next(model.parameters()).device
    inputs = [load_image(path)[1].to(device) for path in paths]
    originals = [explain(model, x) for x in inputs]

    broken = copy.deepcopy(model)
    stages = [("head", [broken.head, broken.norm])]
    for index in reversed(range(len(broken.blocks))):
        stages.append((f"block {index}", [broken.blocks[index]]))
    stages.append(("embeddings", [broken.patch_embed]))

    curves = {name: [] for name in METHODS}
    sample = [("Trained", overlay(load_image(paths[0])[0],
                                  originals[0]["gradient_rollout"]))]
    shown = {"head": "head", "block 9": "to block 9",
             "block 6": "to block 6", "embeddings": "all layers"}

    for stage, modules in stages:
        for module in modules:
            reinitialise(module)
        if stage == "embeddings":
            with torch.no_grad():
                torch.nn.init.trunc_normal_(broken.pos_embed, std=0.02)
                torch.nn.init.trunc_normal_(broken.cls_token, std=0.02)

        results = [
            explain(broken, x, original["target"])
            for x, original in zip(inputs, originals)
        ]
        for name in METHODS:
            curves[name].append(float(np.mean([
                similarity(original[name], result[name])
                for original, result in zip(originals, results)
            ])))
        if stage in shown:
            sample.append((shown[stage], overlay(load_image(paths[0])[0],
                                                 results[0]["gradient_rollout"])))
        print(f"  randomisation: {stage}", flush=True)

    make_panel(sample, size=260).save(output / "randomization_maps.png")

    labels = [stage for stage, _ in stages]
    figure, axis = plt.subplots(figsize=(9, 4.2))
    for name in METHODS:
        axis.plot(labels, curves[name], marker="o", linewidth=2,
                  color=COLOURS[name], label=TITLES[name])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel("Rank correlation with trained-model map")
    axis.set_xlabel("Layers randomised, cumulative from left to right")
    axis.tick_params(axis="x", rotation=45)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / "randomization.png", dpi=150)
    plt.close(figure)

    return {
        "images": len(paths),
        "stages": labels,
        "spearman": curves,
        "after_full_randomisation": {n: curves[n][-1] for n in METHODS},
    }


def format_report(report: dict) -> str:
    """Render the numbers as a readable plain-text table."""

    def line(name, value):
        mean, low, high = value
        return f"  {TITLES[name]:<20}{mean:7.3f}   [{low:.3f}, {high:.3f}]"

    text = ["IMPLEMENTATION CHECKS"]
    for key, value in report["implementation"].items():
        text.append(f"  {key:<42}{value:.2e}")

    faithfulness = report["faithfulness"]
    text.append(f"\nFAITHFULNESS ({faithfulness['images']} images, mean and 95% CI)")
    for kind, note in (("deletion", "lower is better"),
                       ("insertion", "higher is better")):
        text.append(f" {kind} AUC, {note}")
        text += [line(n, v) for n, v in faithfulness[kind].items()]
        text.append(f" {kind}: paired advantage of gradient rollout (positive = better)")
        text += [
            line(n, v)
            for n, v in faithfulness[f"{kind}_gradient_rollout_advantage"].items()
        ]

    grid = report["localisation"]
    text.append(f"\nLOCALISATION ({grid['grids']} grids, {grid['targets']} targets, "
                "chance 0.250)")
    for key in ("heat_in_target_quadrant", "peak_in_target_quadrant"):
        text.append(f" {key.replace('_', ' ')}")
        text += [line(n, v) for n, v in grid[key].items()]

    text.append("\nCLASS SENSITIVITY (correlation of dog map and cat map, lower is better)")
    for name, value in report["class_sensitivity"]["spearman_between_class_maps"].items():
        text.append(f"  {TITLES[name]:<20}{value:7.3f}")

    random_test = report["randomisation"]
    text.append(f"\nMODEL RANDOMISATION ({random_test['images']} images)")
    text.append("  correlation with the trained-model map, near 0 is better")
    text.append(f"  {'':<20}{'head only':>10}{'all layers':>12}")
    for name in METHODS:
        values = random_test["spearman"][name]
        text.append(f"  {TITLES[name]:<20}{values[0]:10.3f}{values[-1]:12.3f}")

    return "\n".join(text) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the ViT heatmaps.")
    parser.add_argument("--num-images", type=int, default=100,
                        help="images for the faithfulness and grid tests")
    parser.add_argument("--randomisation-images", type=int, default=20)
    parser.add_argument("--data", default="data", help="image cache folder")
    parser.add_argument("--output", default="validation_results")
    parser.add_argument("--weights", help="local weights file, to skip the download")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 16 <= args.num_images <= 1000:
        raise SystemExit("--num-images must be between 16 and 1000.")

    torch.manual_seed(0)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pair_image = Path(__file__).parent / "samples" / "catdog.png"

    model = load_model(pick_device(args.device), args.weights)
    print("Downloading sample images if needed...", flush=True)
    paths = download_images(Path(args.data), args.num_images)

    report = {}

    def save_progress() -> None:
        (output / "metrics.json").write_text(json.dumps(report, indent=2))

    print("1/5 implementation checks", flush=True)
    report["implementation"] = check_implementation(model, load_image(pair_image)[1])
    if not implementation_passed(report["implementation"]):
        raise SystemExit(f"Implementation check failed: {report['implementation']}")

    print("2/5 deletion and insertion", flush=True)
    report["faithfulness"] = check_faithfulness(model, paths, output)

    save_progress()

    print("3/5 grid localisation", flush=True)
    report["localisation"] = check_localisation(model, paths, output)

    save_progress()

    print("4/5 class sensitivity", flush=True)
    report["class_sensitivity"] = check_class_sensitivity(model, pair_image)

    save_progress()

    print("5/5 model randomisation", flush=True)
    subset = paths[: args.randomisation_images]
    report["randomisation"] = check_randomisation(model, subset, output)

    text = format_report(report)
    save_progress()
    (output / "summary.txt").write_text(text)
    print("\n" + text)
    print(f"Results saved in {output}/")


if __name__ == "__main__":
    main()
