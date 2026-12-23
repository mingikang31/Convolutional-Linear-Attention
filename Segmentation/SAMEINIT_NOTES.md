# `sameinit`: the attention init fix and the full rerun

Session notes, 2026-12-23 (times in UTC). Node: `a100-torch-2-of-4`, used for segmentation only.

To apply the init fix in other parts of the project (DiT and so on), see `ATTENTION_INIT_FIX.md`.

## Summary

- The SegFormer comparison between attention types was unfair because of two setup problems. Both are fixed.
- With the fixes, softmax, MHLA and CLA perform about the same in SegFormer-B1. The old large gaps came from the setup.
- The whole suite (80 configurations × CUB, Pets, VOC = 240 runs) is being rerun with the fixes. Started 2026-12-23 03:49, expected to finish around 2026-12-28.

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
- `run_all_sameinit.sh`: the full suite. Running.
- `compare.py`: writes the old vs. new table.

Where to look in `eval_sameinit/`:
- `comparison.md`: old vs. new mIoU and training loss
- `summary.md`, `summary.csv`: tables per experiment script
- `report/report.md`: the full report

## Results so far: SegFormer-B1

Test mIoU (%), old → new, one seed:

| Attention | CUB | Pets | VOC | Params (M) | ms/img (CUB) |
|---|---|---|---|---|---|
| Softmax | 74.8 → 90.5 | 79.6 → 93.4 | 4.7 → 24.0 | 13.7 | 7.9 |
| MHLA | 91.0 → 91.0 | 93.9 → 93.8 | 22.8 → 23.0 | 11.8 | 8.6 |
| CLA | 90.1 → 91.1 | 91.8 → 93.4 | 17.3 → 24.9 | 11.8 | 9.3 |

- **Supported claim:** CLA matches softmax with 14% fewer parameters.
- **Not supported any more:** "CLA beats softmax in SegFormer".
- The remaining gaps (at most 0.6 points on CUB and Pets, 1.9 on VOC) are too small to rank with one seed.
- CLA is not faster than softmax in SegFormer, whose softmax attention uses reduced K/V.
- For CLA only the init changed, so its gain comes from the init. For softmax, the init and LayerNorm were fixed together, so their separate effects are unknown.

## What is running

tmux session `sameinit_all`, log `~/seg_sameinit_all.log`. It keeps running after you disconnect.

1. SegFormer: B0, B2, 512 px and the CLA options (about 21 h)
2. Everything else (about 4 days)
3. One retry of failed runs

```bash
tmux attach -t sameinit_all                 # detach: Ctrl+b, then d
tail -f ~/seg_sameinit_all.log
find ~/Convolutional-Linear-Attention/Segmentation/eval_sameinit -name metrics.json | wc -l    # finished runs, of 240
cat ~/Convolutional-Linear-Attention/Segmentation/eval_sameinit/failed.txt                     # failures, if any
```

To resume after a node restart (finished runs are skipped, an interrupted one starts over):

```bash
tmux new -s sameinit_all
bash ~/Convolutional-Linear-Attention/Segmentation/test_scripts_sameinit/run_all_sameinit.sh 2>&1 | tee -a ~/seg_sameinit_all.log
```

**While it runs**
- Don't edit or pull changes to the code in `Segmentation/` or `Module/`: every run loads it fresh, so a change would affect the remaining runs.
- Don't delete `last.pt` files from `results_sameinit/`: a run without one counts as unfinished and is trained again on a restart.
- Don't run other GPU jobs: they distort the timings, and the full-resolution U-Net runs can run out of memory (this happened in the first suite).

## Node and disk

- 1× A100-SXM4 40 GB, 32 cores, 115 GB RAM. Python: `~/dit-venv/bin/python` (torch 2.15, CUDA 13.2). Data: `~/seg_data`.
- Disk: 58 GB in total, 30 GB free on 2026-12-23. The suite's fp16 checkpoints need about 13 GB in total (27 GB in fp32).
- `~/Export-torch-2-of-4` was emptied and kept for later exports. To export the new results without checkpoints:

```bash
mkdir -p ~/Export-torch-2-of-4/Segmentation
rsync -a --exclude='*.pt' ~/Convolutional-Linear-Attention/Segmentation/{eval_sameinit,results_sameinit} ~/Export-torch-2-of-4/Segmentation/
```

## Still to do

- [ ] **Before committing:** `setup_jetstream.sh` has an uncommitted edit containing a real Hugging Face token. Restore the `hf_...` placeholder (the token belongs in `.env`, which is git-ignored) and consider rotating the token.
- [ ] **Commit** the code changes, scripts, notes and new results. Nothing from this session is committed yet.
- [ ] **When the suite finishes:** read `comparison.md`, then update the README tables and the paper. Until then, don't use the old SegFormer rows (B0, B1, B2, 512 px) or the old SegFormer CLA options, including the local branch's +4.3 on VOC.
- [ ] **More seeds** for the comparisons the paper relies on. Everything so far is one seed.
- [ ] **VOC:** U-Net and SegFormer train from scratch and stay weak there. Use the models with pretrained backbones for VOC claims.
- [ ] **DiT:** CLA and MHLA also start from different weight scales there (see the README), which may explain part of their FID gap (97.5 vs. 91.9). Not tested.
