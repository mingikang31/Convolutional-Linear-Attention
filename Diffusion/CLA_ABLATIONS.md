# CLA ablations in DiT: ideas, runs and results

What we tried, what is running and what we have not done. Update the status table whenever a run starts or finishes.
Last update: 2026-12-31. **Nothing is running on any node** (paused to sync the nodes and reboot Torch 3 and Torch 4).

**Question:** plain CLA is far behind softmax attention in DiT-B/2 (FID 97.5 vs. 36.3). Which change to CLA closes the gap?

**Setup:** DiT-B/2, Imagenette 256 px, 3000 epochs, batch 64, seed 0, 10K samples, cfg 1.5. Every ablation is run 11 (CLA with
the new init: elu+1, stride 1, 1x1 dynamic kernel) with **one** change. Scripts: `DiT/experiments/`.

## Status

Status: `RUNNING`, `QUEUED`, `DONE`, `FAILED`, `NOT RUN`, `CANCELLED`.

| Run | Change from 11 | Status | Est. training | FID | Notes |
|---|---|---|---|---|---|
| 11 `dit_b2_cla_sameinit` | baseline | DONE | 63 h | 92.80 | compare every row below with this |
| 19 `dit_b2_cla_dynkernel3` | 3x3 dynamic kernel | DONE | 73 h | 44.37 | best CLA so far |
| 18 `dit_b2_cla_dynkernel2` | 2x2 dynamic kernel | DONE | 67 h | 51.32 | |
| 14 `dit_b2_cla_focused` | focused feature map | **CANCELLED** | 73 h | | stopped 2026-12-31 at step 324,000 of 441,000 for a driver reboot; no checkpoint, must start over |
| 12 `dit_b2_cla_relu` | ReLU feature map | DONE | 60 h | 183.69 | worst run; final loss 0.175 vs. 0.125 for run 11 |
| 13 `dit_b2_cla_softmax` | softmax feature map | DONE | 63 h | 79.73 | best feature map so far |
| 15 `dit_b2_cla_performer` | Performer feature map | DONE | 67 h | 112.04 | worse than 11 by 19.2; training took 65 h |
| 16 `dit_b2_cla_kvstride2` | K/V stride 2 | DONE | 59 h | 77.31 | |
| 17 `dit_b2_cla_kvstride4` | K/V stride 4 | DONE | 59 h | 117.15 | |

Each run also needs about 3 h for samples and metrics. Times of finished runs are measured; the others are run
03's 63 h, scaled by a short speed test.

### FLICK (20-23)

`Module/FLICK.py` in DiT-B/2 (`--attention flick`), with elu+1, pointwise projections and the matched init. They were
started on two nodes: 22 then 21 on `a100-torch-3-of-4`, 23 then 20 on `a100-torch-7-of-7`.

| Run | FLICK setting | Status | Est. training | FID | Notes |
|---|---|---|---|---|---|
| 22 `dit_b2_flick_conv3` | 3x3 conv readout, K/V pooled to 8x8 | DONE | 87 h | 36.50 | level with softmax (36.27). FLICK's original operator |
| 21 `dit_b2_flick_regional2` | 2x2 regional summaries | **CANCELLED** | 92 h | | stopped 2026-12-31 at step 151,000 of 441,000 for a driver reboot; no checkpoint, must start over |
| 23 `dit_b2_flick_static3` | learned 3x3 conv | trained, not scored (7-of-7) | 60 h | | finished training 2026-12-31, no metrics in the repo yet. Control for 22; 121M parameters |
| 20 `dit_b2_flick_linear` | one global summary | NOT RUN | 90 h | | baseline for 21 and 22; compare with 11 |

- 20-22 have 137M parameters instead of 130M: FLICK's squeeze-excite bias adds 7M.
- FLICK's default feature map (`relu_pow_norm`) is not used: its norm runs over the whole batch, so the images in a batch,
  which have different noise levels, would affect each other.
- 3x3 Q/K/V projections, the best FLICK setting on CIFAR-10, are left out: the model would grow to 307M parameters.

### Running a queue

```bash
tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh <script name> ...'
cat ~/dit_queue.log                               # start, end or failure of each run
tail -f ~/dit_<script name>.log                   # output of one run
```

- If one run fails, the next one still starts. Finished runs are skipped when the same command is run again.
- **Do not edit or pull `Module/` or `Diffusion/DiT/` on a node until its queue has ended.** Training loads the code when it
  starts, and scoring loads it again.
- Only the final checkpoint is saved and `train.py` cannot resume: a crash or reboot loses that run's training.

## Results so far

Finished runs, sorted by FID. Full table: `DiT/eval/dit_eval_1/summary.md`. One seed each.

| Run | Attention | Init | FID | sFID | Precision | Recall |
|---|---|---|---|---|---|---|
| 07 DiT | KVT, top-64 | same either way | 33.87 | 47.59 | 0.418 | 0.311 |
| 05 FCDiT | softmax | legacy | 36.04 | 50.71 | 0.408 | 0.298 |
| 01 DiT | softmax | same either way | 36.27 | 50.32 | 0.402 | 0.289 |
| 22 DiT | FLICK, 3x3 conv readout | fused | 36.50 | 51.92 | 0.399 | 0.289 |
| 08 DiT | ConvNN, k = 9 | legacy | 40.32 | 46.41 | 0.379 | 0.336 |
| 19 DiT | CLA, 3x3 dynamic kernel | fused | 44.37 | 55.89 | 0.349 | 0.257 |
| 06 FCDiT | CLA + 2x2 blocks + 3x3 local branch | legacy | 44.88 | 55.74 | 0.359 | 0.285 |
| 18 DiT | CLA, 2x2 dynamic kernel | fused | 51.32 | 57.22 | 0.305 | 0.237 |
| 16 DiT | CLA, K/V stride 2 | fused | 77.31 | 63.98 | 0.207 | 0.231 |
| 13 DiT | CLA, softmax map | fused | 79.73 | 63.50 | 0.201 | 0.209 |
| 02 DiT | MHLA | same either way | 91.85 | 67.31 | 0.169 | 0.217 |
| 11 DiT | CLA | fused | 92.80 | 68.01 | 0.166 | 0.223 |
| 04 FCDiT | CLA | legacy | 97.21 | 70.18 | 0.157 | 0.216 |
| 03 DiT | CLA | legacy | 97.50 | 69.14 | 0.157 | 0.234 |
| 15 DiT | CLA, Performer | fused | 112.04 | 73.11 | 0.132 | 0.269 |
| 17 DiT | CLA, K/V stride 4 | fused | 117.15 | 76.95 | 0.121 | 0.229 |
| 12 DiT | CLA, ReLU | fused | 183.69 | 81.27 | 0.047 | 0.277 |

## The ideas

### Matched init (11)
CLA's Q/K/V weights used to start 1.15-1.41x larger than softmax's and MHLA's (`DiT/fixed_errors.md`, section 8). With equal
weights CLA and MHLA compute the same function, so we expect 11 to land near MHLA's 91.85, not near softmax.

### Larger dynamic kernel (18, 19): new code
CLA applies its context as a dynamic 1x1 convolution on phi(Q). With `--attn-dynamic-kernel K` that kernel is K x K:

    A_delta = sum_j phi(k_{j+delta}) [v_j, 1]^T          one matrix per kernel offset delta
    Y_i     = sum_delta A_delta^T phi(q_{i+delta})       a K x K convolution
            = sum_j [ sum_delta phi(q_{i+delta})^T phi(k_{j+delta}) ] v_j

- **Meaning:** still exact linear attention, but two positions are compared by their K x K neighborhoods.
- **Why it may help:** the attention matrix's rank limit per head rises from 64 (1x1) to 256 (2x2) or 576 (3x3), and there are
  256 tokens. A low rank is a known weakness of linear attention. No parameters are added.
- **Cost (attention only):** K^2 times. Measured per training step without the VAE: +12% (2x2) and +30% (3x3).
- **Open question:** does lifting the rank limit improve FID, or is locality what CLA lacks (see run 06)?

### Feature maps (12-15)
All earlier CLA and MHLA runs use elu(x) + 1, which is never close to zero and so gives rather flat attention.
- **ReLU (12):** can be exactly zero. Used by EfficientViT and SANA.
- **Softmax (13):** over channels for Q, over positions for K (Efficient Attention).
- **Focused (14):** relu(x)^3 with the norm kept, sharper attention (FLatten).
- **Performer (15), new code:** random features that approximate softmax attention. With 64 features per head the approximation is
  rough (relative error above 1 on unit-variance inputs), hence the low priority.
  **Result:** FID 112.04 vs. 92.80 for run 11, the worst run so far. Recall is higher (0.269 vs. 0.223), precision lower
  (0.132 vs. 0.166). The rough approximation may be the reason; more random features would test that.

### Strided K/V projection (16, 17): new option in DiT
K and V come from an 8x8 (stride 2) or 4x4 (stride 4) grid instead of 16x16. Q keeps its resolution, which sets the output's.
- We use a **depthwise** strided conv that starts as average pooling: the model stays at 130M parameters. The full strided conv
  (`--attn-kv-stride-type full`) grows it to 172M (stride 2) or 342M (stride 4), so its result would mix two effects.
- It barely saves time at 256 tokens (about 5% per step), so this tests quality, not speed.

## Not done yet

- [ ] Run 14 again from the start.
- [ ] FLICK: score 23, then run 21 (again from the start) and 20.
- [ ] Run 08-10 with the new init: `08_dit_b2_convnn_init.sh`, `09_dit_b2_convnn_sampled_init.sh`, `10_dit_b2_convnn_fast_init.sh`.
- [ ] **Split run 06:** only the local branch (`--attn-local-kernel 3`) and only block mixing (`--attn-num-blocks 2`), with the new
      init. Together they gave 97.2 -> 44.9, and we do not know which one matters. No scripts yet.
- [ ] Combine what works, e.g. a larger dynamic kernel with the local branch. (Dynamic kernel > 1 does not work with block mixing
      or K/V stride.)
- [ ] More seeds for any comparison the paper relies on.

## Log

- **2026-12-23:** corrected run 08's record (legacy init). Added the Performer map, depthwise K/V stride, K x K dynamic kernel and
  scripts 12-19. Checked against explicit N x N references (`python -m Module.test_attention`); existing CLA models give identical
  outputs. `summarize.py` now keeps loss and speed of runs whose log is on another machine. Started the queue 19 -> 18 -> 14.
- **2026-12-28:** run 15 (Performer) finished on `a100-torch-7-of-7`: FID 112.04. Started 23 -> 20 on the same node.
- **2026-12-31:** 12, 13, 16, 17, 18 and 19 are done. Run 14 was cancelled at step 324,000 because an automatic NVIDIA update broke
  `nvidia-smi` on Torch 4 until a reboot. All nodes paused and synced.
- **2026-12-31:** run 22 (FLICK, 3x3 conv readout) finished on `a100-torch-3-of-4`: FID 36.50, level with softmax (36.27; one
  seed), with 137M parameters and 46% more training time. Run 23 will tell whether the input-dependent kernel or just the 3x3
  conv is responsible. Run 21 was cancelled at step 151,000 for the same `nvidia-smi` problem and reboot as run 14.
