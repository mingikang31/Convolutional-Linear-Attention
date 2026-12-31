# CLA ablations in DiT: ideas, runs and results

What we tried, what is running and what we have not done. Update the status table whenever a run starts or finishes.
Last update: 2026-12-31. **Nothing is running on any node.** Runs 24-27 (locality) are written; the plan for the five
diffusion A100s, old runs included, is in [Node plan](#node-plan-5-a100s-from-2026-12-31).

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

### Locality: MixFFN and dynamic kernel + local branch (24-27)

Every change that brought CLA closer to softmax added locality (dynamic kernel 3: 92.8 -> 44.4; blocks + local branch
in FCDiT: 97.2 -> 44.9; FLICK's 3x3 conv readout: 36.5), and K/V stride, which removes local detail, made it worse.
These four runs add more of it. 24 and 25 change one thing from 11 and 19; 26 is the control for MixFFN; 27 combines.

| Run | Change | Status | Est. training | FID | Notes |
|---|---|---|---|---|---|
| 24 `dit_b2_cla_mixffn` | 11 + MixFFN (`--ffn mix`) | QUEUED | ~66 h | | +0.37M parameters. Compare with 11 and with 26 |
| 25 `dit_b2_cla_dynkernel3_local3` | 19 + 3x3 local branch | QUEUED | ~74 h | | compare with 19 (44.37) |
| 26 `dit_b2_mha_mixffn` | 01 (softmax) + MixFFN | QUEUED | ~63 h | | control: if softmax gains as much, MixFFN is not a CLA fix |
| 27 `dit_b2_cla_dynkernel3_local3_mixffn` | 25 + MixFFN | QUEUED | ~77 h | | everything together |

Times are estimates (runs 01, 11 and 19 plus the depthwise convs), not measured. `--ffn mix` is new code: the block's
MLP becomes Linear -> 3x3 depthwise conv on the 16x16 token grid -> GELU -> Linear (`MixMlp` in `DiT/models.py`; the conv
keeps PyTorch's default init). Checkpoints without the option load with the original MLP.

### Node plan (5 A100s, from 2026-12-31)

Each line is one queue, run with `run_queue.sh` (below). Times include ~3 h of scoring per run; ConvNN 09 has never run,
so its time is unknown. First wave: the four new runs and run 21, the longest. Second wave: the remaining old runs.

| Node | Queue | Est. total | Why |
|---|---|---|---|
| A `a100-torch-7-of-7` | 23 (score only, ~3 h) -> 24 (~69 h) -> 20 (~93 h) | ~165 h | run 23's checkpoint is on this node |
| B `a100-torch-3-of-4` | 21 (~95 h) -> *open* | ~95 h + | the open slot is for whatever 24-27 suggest (e.g. split run 06, or FLICK's normalization in CLA) |
| C `a100-torch-4-of-4` | 25 (~77 h) -> 14 (~76 h) | ~153 h | |
| D `a100-torch-6-of-7` | 27 (~80 h) -> 08_init (~91 h) | ~171 h | 08_init: ConvNN with the matched init (08 took 88 h) |
| E `a100-torch-5-of-7` | 26 (~66 h) -> 09_init (unknown) | ~66 h + | |

```bash
# On every node first (nothing may be running there): get the new code
cd ~/Convolutional-Linear-Attention && git pull
# Node A
tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh 23_dit_b2_flick_static3 24_dit_b2_cla_mixffn 20_dit_b2_flick_linear'
# Node B
tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh 21_dit_b2_flick_regional2'
# Node C
tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh 25_dit_b2_cla_dynkernel3_local3 14_dit_b2_cla_focused'
# Node D
tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh 27_dit_b2_cla_dynkernel3_local3_mixffn 08_dit_b2_convnn_init'
# Node E
tmux new -d -s cla_queue 'bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/run_queue.sh 26_dit_b2_mha_mixffn 09_dit_b2_convnn_sampled_init'
```

- 14 and 21 start over: their earlier folders have no `final_save.pt`, so `train.py` makes a new numbered folder.
- Results land on five machines; copy each node's `eval/dit_eval_1/<run>/` back into the repo and rerun
  `experiments/summarize.py` for one table.
- Node B's queue ends after ~4 days, around when 24 finishes, so its second run can be chosen from the first results.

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
  Layer benchmark of 2026-12-31 (A100, bf16, C = 256, batch 4): at 256 tokens 3.4 ms vs. 2.3 ms for plain CLA and
  1.5 ms for softmax; at 128x128 1.8x plain CLA's time and 2.4x its memory, still 1.5x faster than softmax. In 3D the
  kernel has 27 offsets and costs 4.7x plain CLA (README, "FLICK and CLA's dynamic kernel").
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

### MixFFN (24, 26, 27): new code
A 3x3 depthwise conv in the FFN (SegFormer's Mix-FFN; SANA uses a similar conv FFN with linear attention). CLA does best
in SegFormer, whose FFN has this conv, and the local branch helped CLA most on Moving MNIST (62 -> 46 MSE). Linear
attention is global but blurry; the conv adds local detail in every block at almost no cost. 26 tells whether it helps
softmax as much, in which case it is a general improvement rather than a fix for CLA. Also queued in segmentation
(`Segmentation/experiments/11_mixffn.sh`) and 3D (`3D-problems/experiments/15_mixffn.sh`).

### Dynamic kernel + local branch (25, 27)
The two best CLA changes act on different things: the 3x3 dynamic kernel compares positions by their neighborhoods
inside the attention, the local branch adds a 3x3 depthwise conv of V to its output. Both work together in the code
(`dynamic_kernel_size > 1` with `local_kernel_size`). Also queued in segmentation (`12_dynkernel_local.sh`) and 3D
(`16_dynkernel_local.sh`, without the 10,240-position video runs, which would not fit in memory).

### Ideas not scheduled yet (in order)
1. **Why does FLICK's conv readout (36.5) beat CLA's 3x3 dynamic kernel (44.4)?** Score 23 first. Then port FLICK's
   pieces to CLA one at a time: its normalization (mean over positions and a LayerNorm on the output, no per-query
   denominator), its squeeze-excite bias, and K/V pooling to 8x8.
2. **Sharper attention:** rerun 14 (focused feature map; queued on node C), or a learnable temperature on phi.
3. **Softmax / CLA hybrid:** softmax attention in a few blocks, CLA in the rest.
4. **Split run 06** (below).
5. **Global response normalization (GRN, ConvNeXt V2):** low priority. It adds a per-channel statistic over all
   positions, but linear attention is already global; what it lacks is focus and locality.
6. **More tokens:** DiT at 512 px (1,024 tokens), where CLA's speed starts to matter.

## Not done yet

- [ ] Run 14 again from the start (node C, second).
- [ ] FLICK: score 23 (node A, first), then run 21 again from the start (node B) and 20 (node A, third).
- [ ] Run 24-27 (nodes A, C, D, E, first).
- [ ] Run 08-10 with the new init: `08_dit_b2_convnn_init.sh` (node D), `09_dit_b2_convnn_sampled_init.sh` (node E),
      `10_dit_b2_convnn_fast_init.sh` (not scheduled; needs triton).
- [ ] **Split run 06:** only the local branch (`--attn-local-kernel 3`) and only block mixing (`--attn-num-blocks 2`), with the new
      init. Together they gave 97.2 -> 44.9, and we do not know which one matters. No scripts yet.
- [x] Combine what works: dynamic kernel 3 + local branch is run 25 (27 adds MixFFN). (Dynamic kernel > 1 does not work
      with block mixing or K/V stride.)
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
- **2026-12-31:** added `--ffn mix` (MixFFN) to DiT and FCDiT and scripts 24-27 (MixFFN, dynamic kernel 3 + local
  branch, softmax + MixFFN, all together), plus the same ablations in segmentation (11-13) and 3D (15, 16). Old
  checkpoints load unchanged. Checked locally: every new configuration builds and runs forward and backward, and
  `python -m Module.test_attention` passes. Wrote the plan for the five diffusion nodes (above). The A100 layer
  benchmark of FLICK and the dynamic kernel finished (README, "FLICK and CLA's dynamic kernel").
