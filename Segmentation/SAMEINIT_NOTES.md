# `sameinit`: the attention init fix and the full rerun

Session notes, 2026-12-23 (times in UTC). Node: `a100-torch-2-of-4`, used for segmentation only.

To apply the init fix in other parts of the project (DiT and so on), see `ATTENTION_INIT_FIX.md`.

## Summary

- The SegFormer comparison between attention types was unfair because of two setup problems. Both are fixed.
- With the fixes, softmax, MHLA and CLA perform about the same in SegFormer. The old large gaps came from the setup.
- The whole suite (80 configurations × CUB, Pets, VOC = 240 runs) was rerun with the fixes: started 2026-12-23 03:49, finished 2026-12-29 04:50, 240 of 240 evaluated, no failures.
- FLICK and extra seeds (162 runs) finished 2026-12-31 21:38, no failures: see [FLICK and extra seeds](#flick-and-extra-seeds).

## What was wrong

| Problem | Effect |
|---|---|
| **Different init.** SegFormer's `_init_weights` re-initialized `Conv2d` but not `nn.Linear`. CLA and softmax use 1×1 convs; MHLA, KVT and ConvNN use `nn.Linear`. | CLA's and softmax's projections started 1.7–2.4× larger than MHLA's |
| **Missing LayerNorm.** Softmax (`mha`) shrinks K/V with a strided conv. The original SegFormer follows it with a LayerNorm; ours did not. | Together with the init, softmax trained very poorly |

The clues: MHLA beat CLA in SegFormer but tied it in U-Net, although both compute the same attention, and softmax B1 scored below the smaller B0. U-Net has no custom init, so its attention types already started from matching weights.

## What was changed

| File | Change |
|---|---|
| `models/blocks.py` | `init_attention_projections`: every attention's Q/K/V/output projections start from a truncated normal (std 0.02) with zero bias |
| `models/segformer.py` | `ReducedAttention2d` for `mha`: strided conv → LayerNorm → pointwise K/V projection, as in the original. Softmax B1 goes from 15.1M to 13.7M parameters |
| `models/__init__.py` | Option `--attn-same-init`, **on by default for every model**. `--no-attn-same-init` gives the old model. Checkpoints without the option load as the old model |
| `experiments/common.sh` | `HALF_CKPT=1` stores each checkpoint in fp16 after its evaluation (off by default) |
| `experiments/halve_ckpt.py` | Does the fp16 conversion |
| `../README.md` | SegFormer section: old rows marked as superseded, new B1 results added |

- Epochs, batch size, learning rate and seed are unchanged, so old and new runs compare directly.
- The existing scripts in `experiments/` now use the new init too, because it is the default.
- The LayerNorm fix affects only SegFormer with `mha`. In U-Net, DeepLabV3+ and PSPNet, only the attention init changes.
- 12 of the 80 configurations have no attention (plain models and the `rep_none` controls), so the fix does not affect them. Their reruns mainly measure run-to-run noise.

**Checked before launch:** all 80 configurations build with the right init; 76 of them (all but the four full-resolution `lv5` ones) also passed a forward and backward pass at 256 px; with the option off, SegFormer-B1's initial weights were identical to the old code; an fp16 checkpoint scored 0.3622 mIoU against 0.3623 before conversion.

## Folder names

| Folder | Contents |
|---|---|
| `eval/experiments/`, `results/experiments/` | **Old** results, before the fix (240 runs) |
| `eval_sameinit/` | **New** test metrics (`<dataset>/<config>/metrics.json`, `vis_test.png`) and the summary files |
| `results_sameinit/` | **New** training output: logs, `history.json`, `args.json`, `last.pt` (fp16, git-ignored) |
| `test_scripts_sameinit/` | Scripts for the new runs |

`sameinit` = every attention type gets the same initialization. Configuration names are the same in the old and new folders.

Scripts in `test_scripts_sameinit/`:
- `segformer_b1_sameinit.sh`: the first 9 runs (SegFormer-B1 × mha / mhla / cla × 3 datasets). Finished.
- `run_all_sameinit.sh`: the full suite. Finished 2026-12-29.
- `compare.py`: writes the old vs. new table.

Where to look in `eval_sameinit/`:
- `comparison.md`: old vs. new mIoU and training loss
- `summary.md`, `summary.csv`: tables per experiment script
- `report/report.md`: the full report

## Final results

All tables are in the main README ("Results: 80 configurations on CUB, Pets and VOC"). Test mIoU (%), one seed:

| Model | CUB / Pets / VOC | Reading |
|---|---|---|
| SegFormer-B1 softmax | 90.5 / 93.4 / 24.0 (old: 74.8 / 79.6 / 4.7) | |
| SegFormer-B1 CLA | 91.1 / 93.4 / 24.9 (old: 90.1 / 91.8 / 17.3) | about equal, 14% fewer parameters |
| SegFormer-B2 softmax | 90.6 / 93.7 / 24.4 | |
| SegFormer-B2 CLA | 91.6 / 94.1 / 25.9 | CLA ahead by 0.5–1.5; over three seeds 0.3–1.1 |
| PSPNet, pyramid pooling | 94.8 / 97.9 / 73.5 | |
| PSPNet, softmax instead | 94.7 / 97.9 / 75.1 | |
| PSPNet, CLA instead | 94.7 / 97.8 / 75.6 | +2.1 on VOC, but only +0.8 over three seeds; 38% fewer parameters |
| U-Net + softmax (bottleneck) | 92.8 / 94.4 / – | |
| U-Net + CLA (bottleneck) | 93.4 / 95.2 / – | CLA ahead by 0.5–0.7 |
| U-Net, 3 levels replaced, softmax | 88.9 / 92.2 / – | |
| U-Net, 3 levels replaced, CLA | 88.4 / 91.7 / – | softmax ahead by 0.5 (up to 2.5 at 512 px) |

- **Not supported any more:** "CLA beats softmax in SegFormer" as a general claim, and the local branch's +4.3 on VOC in SegFormer-B1 (now +1.0). In U-Net the local branch still adds 2.1 (CUB) and 1.5 (Pets).
- For CLA only the init changed, so its gain comes from the init. For softmax, the init and LayerNorm were fixed together, so their separate effects are unknown.
- `segformer_b1_cla_kv2`: its strided K/V conv is not covered by the shared init. Read it with care.
- **Noise:** runs without attention moved by up to 0.2 (CUB), 0.9 (Pets) and 0.8 (VOC) points between the two suites.

To resume or repeat the suite: `bash test_scripts_sameinit/run_all_sameinit.sh` (finished runs are skipped).

## FLICK and extra seeds

FLICK (`Module/FLICK.py`) is a collaborator's version of convolutional linear attention. Segmentation uses `FLICKAttentionNd` from `Module/FLICK_3D.py` with 2 spatial dims: with the same weights it returned the same output as `FLICK.py` (largest difference 2e-15), for all four configurations, 1 and 4 heads, and square and non-square grids.

**Option:** `--attention flick`, with `--attn-flick-readout`, `--attn-flick-k`, `--attn-flick-reduction` and `--attn-flick-phi`, the same names and defaults as in diffusion and 3D.

| Configuration | Diffusion script | What it is |
|---|---|---|
| `flick_linear` | 20 | one global summary: FLICK's form of linear attention |
| `flick_regional2` | 21 | 2×2 regions, each query reads its own region |
| `flick_conv3` | 22 | input-dependent 3×3 conv, K/V pooled to 8×8 |
| `flick_static3` | 23 | control: a learned 3×3 conv, no K or V |

| Script (in run order) | Runs | Contents |
|---|---|---|
| `07_flick.sh` | 72 | 4 configurations × SegFormer-B1, B2, U-Net (added at the bottleneck), U-Net (two levels replaced), PSPNet and DeepLabV3+ (context module replaced) |
| `09_flick_512.sh` | 12 | 4 configurations × SegFormer-B1 at 512 px |
| `08_flick_seeds.sh` | 48 | seeds 1 and 2 of SegFormer-B2 and PSPNet |
| `10_seeds.sh` | 30 | seeds 1 and 2 of SegFormer-B2 (softmax, CLA), PSPNet (softmax, CLA) and the original PSPNet |

- They use the settings of the sameinit suite and write into the same folders (`results_sameinit/`, `eval_sameinit/`), so the report puts FLICK next to softmax, MHLA and CLA (sections 12 FLICK and 13 Seeds).
- **Init:** Q/K/V, head and bias projections get the shared init. The learned 3×3 conv of `flick_static3` keeps the model's own conv init.
- **Parameters:** the first three have more than CLA (separate squeeze-excite bias layer): SegFormer-B1 12.6M vs. 11.8M. `flick_static3` has 11.4M.
- **Difference from CLA:** FLICK has no per-query normalizer. It averages over positions and applies a LayerNorm over the whole output map.
- **Pulled `Module/` changes:** three checkpoints of the sameinit suite were evaluated again with the new code and gave the same mIoU (within 0.001 points), so old and new runs are comparable.

**Results** (all tables in the README, "Seeds and FLICK"):

| Model (3 seeds) | CUB | Pets | VOC |
|---|---|---|---|
| SegFormer-B2, softmax | 90.9 ± 0.3 | 93.9 ± 0.2 | 25.0 ± 0.6 |
| SegFormer-B2, **CLA** | 91.6 ± 0.1 | 94.2 ± 0.0 | 26.1 ± 0.6 |
| SegFormer-B2, `flick_linear` | 91.0 ± 0.1 | 93.1 ± 0.2 | 21.7 ± 0.9 |
| SegFormer-B2, `flick_regional2` | 90.5 ± 0.3 | 92.4 ± 0.3 | 20.9 ± 2.5 |
| SegFormer-B2, `flick_conv3` | 90.9 ± 0.3 | 93.1 ± 0.2 | 20.8 ± 0.6 |
| SegFormer-B2, `flick_static3` (control) | 91.0 ± 0.0 | 93.3 ± 0.2 | 27.3 ± 1.2 |
| PSPNet, pyramid pooling | 94.8 ± 0.0 | 97.9 ± 0.0 | 74.3 ± 0.7 |
| PSPNet, softmax | 94.7 ± 0.0 | 97.9 ± 0.0 | 75.3 ± 0.7 |
| PSPNet, **CLA** | 94.7 ± 0.0 | 97.9 ± 0.0 | 75.1 ± 0.4 |
| PSPNet, `flick_linear` | 94.7 ± 0.0 | 97.8 ± 0.0 | 75.1 ± 0.3 |
| PSPNet, `flick_regional2` | 94.7 ± 0.0 | 97.8 ± 0.0 | 73.9 ± 0.6 |
| PSPNet, `flick_conv3` | 94.7 ± 0.0 | 97.9 ± 0.1 | 74.4 ± 0.2 |
| PSPNet, `flick_static3` (control) | 94.8 ± 0.0 | 97.8 ± 0.0 | 70.5 ± 0.4 |

- In SegFormer, CLA beats the FLICK attention configurations, and the 3×3 conv control mostly matches or beats them too.
- In PSPNet on VOC, `flick_linear`, CLA and softmax are level; the control is about 5 points lower.

```bash
tmux attach -t flick_seg          # training; detach: Ctrl+b, then d
tail -f ~/seg_flick.log
tmux attach -t slack_flick        # Slack messages (test_scripts_flick/watch.sh)
```

To resume after a restart, use the commands at the top of `test_scripts_flick/run_flick_and_seeds.sh` and `watch.sh`. While it runs (finished 2026-12-31), don't edit or pull `Segmentation/` or `Module/`, and don't run other GPU jobs.

## MixFFN and dynamic kernel + local branch (queued 2026-12-31)

Two ways to give CLA the local detail linear attention lacks, also queued in DiT (runs 24-27) and 3D (scripts 15, 16).
See the README, "Next steps", item 9, for the reasoning.

**New options** (defaults keep every earlier run unchanged; tags in run folder names in brackets):
- `--attn-ffn pointwise|mix` [`-mixffn`]: the FFN of the replace-mode attention stages. `mix` is SegFormer's MixFFN
  (1×1 → 3×3 depthwise → GELU → 1×1), so the stage is no longer conv-free. Insert-mode blocks and SegFormer always had it.
- `--attn-dynamic-kernel K` [`-dynK`]: CLA's dynamic kernel K×K instead of 1×1 (needs K/V stride 1, no blocks).

| Script | Runs (× 3 datasets) | Contents |
|---|---|---|
| `11_mixffn.sh` | 36 | MixFFN in U-Net levels 2 and 3 and PSPNet (replace), with none / mha / mhla / cla; seeds 0-2. `none` + MixFFN is the control: the depthwise conv alone |
| `12_dynkernel_local.sh` | 35 | CLA with a 3×3 dynamic kernel + 3×3 local branch, the kernel alone and the branch alone, in U-Net levels 2 and 3, PSPNet and SegFormer-B2; seeds 0-2 (`unet_rep_cla_lv2_loc3` seed 0 exists) |
| `13_replace_seeds.sh` | 21 | seeds 1 and 2 of the baselines that had only seed 0: U-Net levels 2 and 3 with none / mha / mhla / cla, PSPNet with mhla (new, seeds 0-2) and none |

```bash
tmux new -s seg_new
bash ~/Convolutional-Linear-Attention/Segmentation/test_scripts_sameinit/run_new_ablations.sh 2>&1 | tee -a ~/seg_new.log
# or split over two nodes:
SCRIPTS=11_mixffn bash .../run_new_ablations.sh                         # node A
SCRIPTS="12_dynkernel_local 13_replace_seeds" bash .../run_new_ablations.sh   # node B
```

- Same settings and folders as the rest of the sameinit suite. `aggregate_results.py` treats `-mixffn` and `-dynK` as
  variants, so they do not replace the default configurations in the main tables; the seeds section averages them.
- **Time (estimated from the training times of the same models, not measured):** about 40 h for 11, 45 h for 12, 25 h
  for 13 on one A100. The 3×3 dynamic kernel costs 1.8× plain CLA's attention in 2D (A100 benchmark of 2026-12-31) and
  2.4× its memory, so 12's CLA runs take somewhat longer than plain CLA.
- **Disk:** about 280 new runs × 40-65 MB fp16 checkpoints = about 15 GB. Export and delete earlier checkpoints first
  if the node has less free (16 GB free on 2026-12-29, before the FLICK runs).
- Do not edit or pull `Segmentation/` or `Module/` on a node while it runs.

## Node and disk

- 1× A100-SXM4 40 GB, 32 cores, 115 GB RAM. Python: `~/dit-venv/bin/python` (torch 2.15, CUDA 13.2). Data: `~/seg_data`.
- Disk: 58 GB in total, 16 GB free on 2026-12-29. The finished suite's fp16 checkpoints take 14 GB; the FLICK and seed runs need about 8 GB more.
- `~/Export-torch-2-of-4` was emptied and kept for later exports. To export the new results without checkpoints:

```bash
mkdir -p ~/Export-torch-2-of-4/Segmentation
rsync -a --exclude='*.pt' ~/Convolutional-Linear-Attention/Segmentation/{eval_sameinit,results_sameinit} ~/Export-torch-2-of-4/Segmentation/
```

## Still to do

- [ ] **Run 11-13** (above) and add the results to the README and the paper.

- [ ] **Paper:** fill in the tables, using the means over seeds for SegFormer-B2 and PSPNet.
- [ ] **VOC:** U-Net and SegFormer train from scratch and stay weak there. Use the models with pretrained backbones for VOC claims.
