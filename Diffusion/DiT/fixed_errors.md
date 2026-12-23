# Fixed errors: DiT on Imagenette2

Notes on why the first Imagenette2 run (`results_imagenette_300_epoch_256_size_128_batch_size/000-DiT-B-4`)
produced pure-noise samples, and what was changed.

## Summary

| # | Problem | Effect | Fix |
|---|---------|--------|-----|
| 1 | Sampling loaded the EMA weights after a short run | Samples were pure colored noise | New `--weights model` option in `sample.py` / `download.py` |
| 2 | `--image-size 128` in `dit_script.sh` | `train.py` refuses to start (only 256 or 512 allowed) | Use 256 (done in `dit_script_2.sh`) |
| 3 | `--cfg-scale 1.0` and 50 sampling steps | Guidance off, weaker class features | `--cfg-scale 4.0`, 250 steps |
| 4 | `nrow=4` in `sample.py` for 10 images | Grid had 2 empty black tiles | `nrow=5` |
| 5 | Script did not match the run it was meant to reproduce | Confusing folder names and settings | Noted below |

---

## 1. EMA weights not ready after a short run (main cause)

### Symptom
`images/sample.png` showed 10 tiles of bright, high-frequency colored noise, with no structure at all,
even though the training loss went down normally (about 0.16 at the end).

### Cause
`train.py` keeps two copies of the network:

- `model`: the weights the optimizer actually trains.
- `ema`: an exponential moving average of those weights, updated after each step by
  `update_ema(ema, model, decay=0.9999)` (`train.py`, `update_ema`).

`find_model()` in `download.py` always loaded `checkpoint["ema"]` from a `train.py` checkpoint.

A decay of 0.9999 is set for the paper's 400K+ step runs. The first Imagenette run was
150 epochs x 73 steps/epoch = **10,950 steps**. After that many steps the EMA still contains

    0.9999 ^ 10950 = e^(-1.095) ≈ 0.33

that is, about **33% of the weights from initialization**.

This hurts DiT in particular because DiT **initializes the final output layer and every adaLN
modulation layer to zero** (`models.py`, `initialize_weights`). Averaging those layers with their
zero starting values shrinks them toward zero. Weight norms in `final_save.pt`:

| Layer | EMA norm / trained norm |
|-------|------------------------|
| `final_layer.linear.weight` | 0.48 |
| `final_layer.adaLN_modulation.1.weight` | 0.52 |
| `blocks.0.adaLN_modulation.1.weight` | 0.39 |
| `x_embedder.proj.weight` (not zero-initialized) | 0.93 |

So the EMA network predicted only about half of the noise at each denoising step. Most of the
starting noise was never removed, and the VAE decoded the leftover noise latent into the colored
noise pattern.

### Check
The same checkpoint was sampled with both weight sets (seed 0, 250 steps):

- `model` weights, cfg 4.0: recognizable, class-matching images (church, garbage truck,
  parachute in blue sky, dog in grass), rough as expected after ~11K steps.
- `ema` weights, cfg 1.0 or 4.0: pure noise, same as the original output.

### Fix
- `download.py`: `find_model(model_name, weights="ema")` takes a new `weights` argument
  (`"ema"` or `"model"`) that picks which state dict to load from a `train.py` checkpoint.
  The default is still `"ema"`, so `sample_ddp.py` and the pretrained checkpoints behave as before.
- `sample.py`: new flag `--weights {ema,model}` (default `ema`), passed to `find_model`.

### When to use which
- Short runs (below roughly 30-50K steps): `--weights model`.
- Long runs (around 100K+ steps): `--weights ema`, usually the sharpest result.
- Another option for short runs: lower `decay` in `update_ema` (in `train.py`) to 0.999, so
  the EMA catches up within about 1-2K steps. This was **not** changed.

## 2. `--image-size 128` is not allowed

`dit_script.sh` passed `--image-size 128`, but both `train.py` and `sample.py` declare
`choices=[256, 512]`, so argparse exits with an "invalid choice" error. The checkpoint's saved args
show the actual first run used `image_size=256`, so the script had been edited after that run.

Training at 128px would also need 128 added to `choices` in both files (latent size 16x16).
`dit_script_2.sh` uses 256.

## 3. Sampling settings

- `--cfg-scale 1.0` turns classifier-free guidance off: the conditional and unconditional
  predictions are mixed 1:0. A scale around 4.0 gives much clearer class features.
- `--num-sampling-steps 50` was raised to 250, the repo default. It takes about 3 seconds for 10 images.

Both were changed in `dit_script.sh`. `--weights model` was added there too.

## 4. Grid layout

`sample.py` saved 10 images with `nrow=4`, leaving 2 empty tiles. Changed to `nrow=5` (5x2 grid).

## 5. Script vs. actual run (no code change)

- `dit_script.sh` writes to `results_imagenette_300_epoch_256_size_256_batch_size` with batch 128
  and 150 epochs, so the folder name doesn't match the settings. The sampled checkpoint came from
  `results_imagenette_300_epoch_256_size_128_batch_size`.
- `--ckpt-every 100` saves a 2.0 GB checkpoint (model + EMA + optimizer state) every 100 steps (about every 1.4 epochs), which fills
  the disk quickly. The first run actually used `ckpt_every=0`. `dit_script_2.sh` uses 10,000.
- `train.py` adds a new numbered folder (`000-...`, `001-...`) under `--results-dir` each time it runs,
  so rerunning into the same results dir does not overwrite earlier runs.

## 6. `sample_ddp.py` hard-coded ImageNet's null class

`sample_ddp.py` generates the large sample batches used for FID. For classifier-free guidance
(`--cfg-scale` > 1) it built the "no class" labels as `torch.tensor([1000] * n)`, which is
ImageNet's null-class index. With `--num-classes 10` the label embedding table only has 11 rows
(indices 0-10), so index 1000 would crash with a CUDA index error.

Fix: `y_null = torch.tensor([args.num_classes] * n)`. A `--weights {ema,model}` flag was also
added, the same as in `sample.py`.

## 7. DiT-B/2 at batch 128 runs out of GPU memory

DiT-B/2 with batch 128 crashed with `CUDA out of memory` after about 40 steps, inside the VAE
encoder. It was fragmentation, not a real shortage: about 19 GB was reserved by PyTorch but
unusable. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before training fixes it
(peak about 35.6 GB of 40 GB, 1.08 steps/sec). `dit_script_3.sh` sets it. No code change.

## 8. Attention types started from different weight scales

Xavier's range depends on the layer's output size. `mha`, `mhla` and `kvt` in DiT compute Q, K and V with one
fused layer (D -> 3D), while CLA, ConvNN and both FCDiT attentions use separate layers, which therefore started
with larger weights. Std at initialization for DiT-B/2:

| Attention | Q | K, V | output |
|---|---|---|---|
| `mha`, `mhla`, `kvt` (DiT) | 0.0255 | 0.0255 | 0.0361 |
| `cla` (DiT), `cla` and `mha` (FCDiT), legacy | 0.0361 | 0.0295 | 0.0361 |
| `convnn*`, legacy | 0.0361 | 0.0361 | 0.0361 |
| every type with `--attn-init fused` | 0.0255 | 0.0255 | 0.0361 |

Fix: `match_fused_qkv_init` (`models.py`) rescales the separate Q/K/V weights after the model's own init. It draws
no random numbers, so with the same seed only the scale changes. `--attn-init fused` is the default for new
training; `legacy` gives the old weights, and checkpoints without the option resolve to it. The layers in `Module/`
did not change. This is recipe B of `Segmentation/ATTENTION_INIT_FIX.md`.

- Runs 01, 02 and 07 are unaffected: their initial weights are identical under both settings.
- Runs 03-06 used the legacy init, and their scripts now pin it. `11_dit_b2_cla_sameinit.sh` is 03 with the fix.
- Inside FCDiT (04 vs. 05), both attentions had the same scales. Only FCDiT vs. DiT comparisons are affected.
- Run 08 (ConvNN) started on 2026-12-19, before the fix, so it also used the legacy init: its Q/K/V weights started
  1.41x larger. Its script now pins `legacy`.
- 09 and 10 have not been run. Their original scripts pin `legacy` too, to match 08.
- `08_dit_b2_convnn_init.sh`, `09_dit_b2_convnn_sampled_init.sh` and `10_dit_b2_convnn_fast_init.sh` are the same
  experiments with `--attn-init fused`. Not run yet.
- The effect on FID is not known yet. Compare 03 with 11, and 08 with 08_init.

## Evaluation metrics (`evaluate_metrics.py`)

The DiT paper measures quality with ADM's TensorFlow evaluator: FID, sFID, Inception Score,
Precision and Recall. `evaluate_metrics.py` contains that evaluator's code, unchanged in what it
computes, plus a `make-ref` command to build a reference batch from Imagenette. It runs in its own
environment, `~/dit-eval-venv`, with TensorFlow, kept separate from the PyTorch training
environment. Two compatibility fixes were needed for current libraries: `np.bool` became `bool`,
and `scipy.linalg.sqrtm(..., disp=False)` falls back to `sqrtm(...)`, because SciPy 1.18 removed
`disp`.

Sanity check: real Imagenette val images (3,925) against the train reference gave IS 11.3,
FID 8.1, Precision 0.71, Recall 0.69.

| Metric | What it measures | Better |
|--------|------------------|--------|
| FID | Distance between Inception feature statistics (mean, covariance) of generated and real images. Covers quality and variety together | lower |
| sFID | Same, but on spatial (17x17) features, so more sensitive to layout and structure | lower |
| Inception Score | Each image confidently looks like one class, and the classes are varied. For 10 classes it tops out around 10-11 | higher |
| Precision | Fraction of generated images that fall inside the real-image distribution (realism) | higher |
| Recall | Fraction of real images covered by the generated distribution (variety) | higher |

FID depends on the number of samples and on the reference set, so Imagenette numbers (10K samples,
9,469 reference images) are only comparable with each other, not with the paper's ImageNet FID-50K.

## Background: key concepts

### `model` weights vs. `ema` weights
`train.py` keeps two copies of the same network:

- **`model`** is the copy the optimizer trains directly. After each batch of 128 images, AdamW
  nudges its weights to reduce that batch's loss.
- **`ema`** is never trained directly. After every training step it is moved slightly toward the
  `model` weights:

  ```python
  ema = 0.9999 * ema + 0.0001 * model      # update_ema() in train.py
  ```

  So `ema` is a running average of the `model` weights. With decay 0.9999 it averages over
  roughly the last 10,000 steps (1 / (1 - 0.9999)).

### Why an EMA is used
Each training step uses only 128 random images and a random noise level, so every update is noisy.
The `model` weights keep jittering around a good solution instead of settling on it. Averaging over
many steps cancels most of that jitter, so the EMA sits close to the center of where the model has
been, which gives cleaner, more consistent images. The DiT paper and most diffusion models sample
from the EMA for this reason. It costs nothing at training time apart from storing a second copy.

The catch is that the average also includes the **starting point** (see problem 1). Both copies go
through the same number of training steps; the EMA just lags behind. In a short run that lag is a
large share of training, so the EMA is still partly the random initial network. In a long run the
starting point's share becomes negligible:

| Training steps | Share of initial weights left in the EMA (0.9999^steps) |
|----------------|--------------------------------------------------------|
| 10,950 (first run) | ~33% |
| 50,000 | ~0.7% |
| 102,000 (`dit_script_2.sh`) | ~0.004% |

For that reason `dit_script_2.sh` samples the final checkpoint with `--weights ema`. For the
intermediate checkpoints it samples both weight sets: early on (e.g. 20K steps) the `model` grid
should look better; somewhere around 40-60K steps the EMA should catch up and then pull ahead.

### `--cfg-scale` (classifier-free guidance)
During training, DiT randomly hides the class label 10% of the time by replacing it with a
"null" class (label 10 for Imagenette). So one network learns two jobs: denoise *given* a class
("this is a church") and denoise with *no* class information.

During sampling, `forward_with_cfg` runs both versions at every step and combines them:

```
prediction = uncond + cfg_scale * (cond - uncond)
```

| `cfg-scale` | Effect |
|-------------|--------|
| 1.0 | Just the conditional prediction; guidance is off (this was the original script's setting) |
| ~4.0 | Pushes samples toward features typical of the class: clearer, more recognizable objects, less variety |
| ~10+ | Oversaturated, distorted images |

### "Steps": two different meanings
1. **Training steps** are optimizer updates, one batch of 128 images each. Imagenette has
   9,469 training images, so 73 steps make one epoch. `dit_script_2.sh` runs 1400 epochs,
   about 102K steps.
2. **Sampling steps** (`--num-sampling-steps`) are the denoising steps used to generate an image.
   The model was trained on 1000 noise levels, from clean to pure noise. Generation starts from
   pure noise and removes it bit by bit. With 250 steps it visits every 4th noise level; with 50,
   every 20th. More steps is slower but usually more accurate; fewer steps means bigger jumps,
   which can lose detail.

## Files changed

- `DiT/download.py`: `find_model` takes a `weights` argument.
- `DiT/sample.py`: `--weights` flag added, `nrow=5`.
- `DiT/sample_ddp.py`: null class uses `--num-classes` instead of 1000; `--weights` flag added.
- `DiT/evaluate_metrics.py` (new): DiT paper metrics (ADM evaluator) plus reference-batch builder.
- `dit_script_3.sh` (new): DiT-B/2 3000-epoch run with the memory setting, sampling and evaluation.
- `dit_eval_script1.sh` (new): evaluates the two DiT-B/4 runs.
- `dit_script.sh`: sampling uses `--weights model`, `--cfg-scale 4.0`, 250 steps.
- `dit_script_2.sh` (new): long training run plus sampling.
