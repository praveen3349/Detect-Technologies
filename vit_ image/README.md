# Which image regions drive a ViT's prediction?

Class-specific heatmaps for a pretrained Vision Transformer, written from scratch
with PyTorch hooks. No Grad-CAM or interpretability library is used.

![Example overlay](outputs/catdog_tiger_cat_overlay.png)

*"tiger cat" on an image that also contains a dog (gradient rollout).*

## How to run

Python 3.10 or newer. A GPU is optional. Tested on Linux, CPU only, with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

The first run downloads the model weights (about 330 MB) from the `timm` GitHub
release and checks their hash. The first validation run also downloads 100 small
sample images. Both need an internet connection once.

```bash
python vit_explain.py --image samples/dog.jpg

python vit_explain.py --image samples/catdog.png --classes "bull mastiff" "tiger cat"

python validate.py

python validate.py --num-images 20 --randomisation-images 4
```

| Command | What it does |
|---|---|
| First | Explains the top prediction |
| Second | Explains two chosen classes (names or indices 0 to 999) |
| Third | Full validation. About an hour on a 2-core CPU, far less on a GPU |
| Fourth | Quick validation. About 6 minutes on a 2-core CPU, with wider error bars |

For each class, `vit_explain.py` writes `*_overlay.png` (the main result) and
`*_comparison.png` (input, main method and two baselines) to `outputs/`.
Use `--weights FILE` to load a weights file you already have, and `--device` to
choose `cpu`, `cuda` or `mps`.

| File | Contents |
|---|---|
| `vit_explain.py` | Model loading, hooks, the three methods, overlay and command line |
| `validate.py` | The five validation checks |
| `samples/` | Two test images |
| `outputs/` | Example overlays |
| `validation_results/` | Numbers and plots from the full run |

## 1. Approach

**Model:** `timm` `vit_base_patch16_224` (ViT-B/16, ImageNet-21k pretraining,
fine-tuned on ImageNet-1k). It splits a 224x224 image into 14x14 = 196 patches,
adds a CLS token, and classifies from the CLS token after 12 blocks.

**Method:** gradient-weighted attention rollout (Chefer, Gur and Wolf, ICCV 2021).
For each block:

```
A_bar = mean over heads of max(0, gradient * attention)
R     = R + A_bar @ R            starting from R = identity
heatmap = R[CLS, patches] reshaped to 14x14
```

**Why this suits a ViT**

* A ViT has no convolutional feature maps. Information moves between regions
  through attention, so attention is the natural thing to follow.
* The prediction is read from the CLS token. The CLS row of `R` says how much
  each patch fed into it, directly or through other patches, across all blocks.
* Raw attention ignores the class. Weighting it by the gradient of one class
  logit keeps the attention that supports that class.
* The identity term accounts for the residual connections.

**Baselines:** plain attention rollout (Abnar and Zuidema, 2020) and Grad-CAM
adapted to tokens.

## 2. Important implementation decisions

* **Hooks on `attn_drop`.** `timm` normally uses fused attention, which never
  materialises the attention matrix. I switch it off and hook `attn_drop`,
  whose output in evaluation mode is the softmax attention. Logits match the
  fused path to within rounding (checked in `validate.py`).
* **Gradients with `torch.autograd.grad`** on the captured tensors, so one
  forward and one backward pass give all three maps. Model weights are frozen
  and the input requires gradients, so the graph is still built.
* **Positive contributions only.** Negative values are clamped before averaging
  heads, so the map shows evidence for the class, not against it.
* **All 12 blocks are used.** I compared starting the rollout at blocks 0, 6, 8
  and 10 on a development set that shares no images with the evaluation set.
  All blocks gave the best insertion and near-best deletion:

  | Variant (development set) | Deletion AUC (lower) | Insertion AUC (higher) | Heat in target quadrant | Correlation after head reset (lower) |
  |---|---|---|---|---|
  | Gradient rollout, all blocks | 0.391 | 0.755 | 0.450 | 0.780 |
  | Gradient rollout, from block 10 | 0.394 | 0.720 | 0.593 | 0.837 |
  | Grad-CAM (tokens) | 0.514 | 0.669 | 0.810 | 0.022 |
  | Attention rollout | 0.473 | 0.743 | 0.250 | 1.000 |

  The task asks which regions contributed most, which deletion and insertion
  measure most directly, so all-block gradient rollout is the main method.
  Grad-CAM is kept because it is clearly better at isolating one object.
* **Overlay on what the model saw.** The image is centre-cropped (90% of the
  short side) and resized to 224. The overlay is drawn on that same crop at its
  original resolution, so heat is never placed on pixels the model did not see.
* **Display scaling.** Each map is scaled to [0, 1] on its own. Colours compare
  regions within one image, not strength between images or classes.

## 3. Assumptions

* "Contributed most" means the regions whose evidence raises the logit of the
  explained class. By default that is the top prediction.
* Input is one natural RGB image. Other modes are converted to RGB, EXIF
  rotation is applied, and objects near the edges may be cropped away.
* These weights expect inputs normalised with mean 0.5 and standard deviation 0.5.
* Heatmap detail is limited to the 14x14 patch grid. Upsampling only smooths it.
* The validation images are one per ImageNet class from
  [EliSchwartz/imagenet-sample-images](https://github.com/EliSchwartz/imagenet-sample-images)
  (pinned commit). They may overlap with training data. That is acceptable for
  testing whether a map reflects the model, but it says nothing about accuracy.

## 4. Adapting the methods to the ViT architecture

| Method | Where it reads | How the CLS token is handled | Grid |
|---|---|---|---|
| Gradient rollout | Softmax attention of all 12 blocks, 197x197 per head | Take its row of `R`, drop its own column | 196 to 14x14 |
| Attention rollout | Same attention, head mean, plus identity, rows re-normalised | Same | 196 to 14x14 |
| Grad-CAM | Tokens after `norm1` of the last block | Dropped before weighting | 196 to 14x14 |

For Grad-CAM, patch tokens play the role of spatial positions and the 768
embedding dimensions play the role of channels. It must read the *input* of the
last attention layer: the classifier sees only the CLS token of the final
output, so patch-token gradients at the output of the last block are zero.

## 5. Validation

`validate.py` runs five checks on the real pretrained model.

| Check | Question it answers |
|---|---|
| Implementation | Do the hooks capture the true attention, and are the gradients right (finite differences)? |
| Deletion and insertion | Do the highlighted patches actually move the class probability? |
| 2x2 grid localisation | With four objects in one image, does the heat go to the requested one? |
| Class sensitivity | Does the map change between "dog" and "cat" on the same image? |
| Cascading model randomisation | Does the map change when the weights are destroyed (Adebayo et al., 2018)? |

The label-randomisation test was not run, because it requires retraining the
model on shuffled ImageNet labels.

Results below are from the full run (`validation_results/summary.txt`), CPU,
PyTorch 2.15, timm 1.0.32. Ranges are 95% bootstrap confidence intervals.

**Implementation**

| Check | Error |
|---|---|
| Logits, fused against hooked attention (max difference) | 3.9e-06 |
| Attention rows summing to 1 | 4.8e-07 |
| Hooked attention against manual recomputation from `q` and `k` | 0 |
| Gradient against finite difference (relative) | 3.3% |

**Deletion and insertion** (100 images, patches ranked by each map)

| Method | Deletion AUC (lower is better) | Insertion AUC (higher is better) |
|---|---|---|
| **Gradient rollout** | **0.344** [0.297, 0.391] | **0.688** [0.642, 0.733] |
| Attention rollout | 0.402 [0.353, 0.451] | 0.662 [0.611, 0.712] |
| Grad-CAM (tokens) | 0.436 [0.383, 0.489] | 0.644 [0.599, 0.689] |
| Random ranking | 0.592 [0.549, 0.633] | 0.534 [0.481, 0.585] |

Compared image by image, gradient rollout's advantage over each of the other
three is above zero at 95% confidence on both metrics. The margin over attention
rollout is small on insertion (0.026 [0.003, 0.049]).

![Deletion and insertion curves](validation_results/deletion_insertion.png)

**2x2 grid localisation** (23 grids, 92 targets, chance 0.25)

| Method | Heat inside the correct quadrant | Peak inside the correct quadrant |
|---|---|---|
| Gradient rollout | 0.448 | 0.870 |
| Attention rollout | 0.250 | 0.250 |
| Grad-CAM (tokens) | 0.775 | 0.935 |

**Class sensitivity** (rank correlation between the "bull mastiff" and
"tiger cat" maps): gradient rollout 0.61, attention rollout 1.00,
Grad-CAM -0.44.

**Model randomisation** (rank correlation with the trained-model map, 20 images)

| Method | Head reset only | All layers reset |
|---|---|---|
| Gradient rollout | 0.74 | -0.05 |
| Attention rollout | 1.00 | 0.13 |
| Grad-CAM (tokens) | 0.10 | -0.02 |

![Randomisation curves](validation_results/randomization.png)

### What the results mean, including the weak points

* Gradient rollout gives the most faithful ranking of patches of the three.
* It is **only partly class-specific**. Under half of its heat lands in the
  correct quadrant, although its peak does so 87% of the time. In
  `validation_results/grid_example.png`, the "stretcher" map puts much of its
  heat on the eel.
* It is **weakly sensitive to the classifier head**. Resetting the head leaves a
  correlation of 0.74, so much of the map reflects where the backbone attends.
  It passes the test only as deeper layers are destroyed.
* **Grad-CAM is better for telling classes apart**, but ranks patches less
  faithfully. Use `*_comparison.png` to see both.
* Attention rollout scores reasonably on deletion and insertion yet cannot
  distinguish classes at all, so those curves alone are not enough.
* Some maps show isolated hot patches in the background, as in the dog example.
* Deletion and insertion create images unlike natural photos, so treat them as
  comparisons between methods, not as absolute scores.

## References

* Chefer, Gur, Wolf. *Generic Attention-model Explainability for Interpreting
  Bi-Modal and Encoder-Decoder Transformers.* ICCV 2021.
* Abnar, Zuidema. *Quantifying Attention Flow in Transformers.* ACL 2020.
* Selvaraju et al. *Grad-CAM.* ICCV 2017.
* Adebayo et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018.
* Petsiuk, Das, Saenko. *RISE* (deletion and insertion metrics). BMVC 2018.

## Sample image sources

* `samples/dog.jpg`: from [pytorch/hub](https://github.com/pytorch/hub).
* `samples/catdog.png`: from
  [hila-chefer/Transformer-Explainability](https://github.com/hila-chefer/Transformer-Explainability).
