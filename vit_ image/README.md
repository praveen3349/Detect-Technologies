# Which image regions drive a ViT's prediction?

Upload a photo and get a heatmap showing which regions of the image pushed a
pretrained Vision Transformer (ViT-B/16) towards its prediction. The method is
written from scratch with PyTorch hooks and tensor operations. No Grad-CAM or
interpretability library (Captum, pytorch-grad-cam and similar) is used.

<img width="1850" height="999" alt="image" src="https://github.com/user-attachments/assets/0dd5c320-eaaf-4624-9453-b525c662f282" />


*Screenshot of the website for a puppy photo. The model predicts "Brittany spaniel" (65.8%). Left to right: the input, gradient rollout (the main method), attention rollout and Grad-CAM. Red and yellow mark the regions that supported the prediction most; here they sit on the face, eyes and ears.*

## Project files

| File | Purpose |
|---|---|
| `app.py` | The whole project: model loading, hooks, the heatmap methods, overlay drawing and the web page |
| `requirements.txt` | Python packages needed |
| `example_output.png` | Example result from the website |
| `README.md` | This file |

## How to run

Requirements: Python 3.10 or newer and an internet connection on the first start. A GPU is optional (it is used automatically if available).

1. Open a terminal in this folder and create an environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows use `.venv\Scripts\activate` instead of the second line.

2. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the website:

   ```bash
   python app.py
   ```

4. Open http://127.0.0.1:5000 in a browser, choose a photo and press "Show heatmap".

The page shows the heatmap on your photo, a comparison with two other methods and
the top 5 predictions. To explain a class other than the top prediction, type its
name (for example `tiger cat`) or ImageNet index (0 to 999) in the optional box.

Notes:

* The first start downloads the model weights (about 330 MB) and caches them.
* On a CPU, one photo takes a few seconds.
* To use a weights file you already have, set `VIT_WEIGHTS=/path/to/file.pth` before running.
* Images up to 15 MB are accepted.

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
  fused path to within rounding (verified during validation).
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
* The images used for validation were one per ImageNet class from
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

I checked the method on the real pretrained model with a separate test script that is not part of this package, so the numbers below are reported, not re-runnable from this zip. Numbers are from 100 ImageNet sample images unless stated.

| Check | Result |
|---|---|
| Hooks capture the true attention | Logits with fused and hooked attention differ by 4e-06; attention rows sum to 1 (error 5e-07); hooked attention equals a manual recomputation from q and k |
| Gradients are correct | Matches a finite-difference estimate to within 3.3% |
| Deletion (patches removed, most relevant first; lower is better) | Gradient rollout 0.344, attention rollout 0.402, Grad-CAM 0.436, random 0.592 |
| Insertion (patches revealed; higher is better) | Gradient rollout 0.688, attention rollout 0.662, Grad-CAM 0.644, random 0.534 |
| Four-object 2x2 grids: peak heat lands on the requested object | Gradient rollout 87%, Grad-CAM 94%, attention rollout 25% (chance) |
| Map changes with the target class | Correlation between "bull mastiff" and "tiger cat" maps: Grad-CAM -0.44, gradient rollout 0.61, attention rollout 1.00 (ignores class) |
| Model randomisation (Adebayo et al., 2018) | After resetting all layers, correlation with the trained map is -0.05 for gradient rollout |

Limits: gradient rollout is only partly class-specific, Grad-CAM separates objects better, and resetting only the classifier head changes gradient rollout's map only partly (correlation 0.74). Label-randomisation was not run because it needs retraining.

## References

* Chefer, Gur, Wolf. *Generic Attention-model Explainability for Interpreting
  Bi-Modal and Encoder-Decoder Transformers.* ICCV 2021.
* Abnar, Zuidema. *Quantifying Attention Flow in Transformers.* ACL 2020.
* Selvaraju et al. *Grad-CAM.* ICCV 2017.
* Adebayo et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018.
* Petsiuk, Das, Saenko. *RISE* (deletion and insertion metrics). BMVC 2018.
