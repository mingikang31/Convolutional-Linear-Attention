**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, fp32, TF32 on. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.4 (1.2–1.4) | 2.2 (2.2–2.3) | 20.3 (20.3–20.3) | 99.7 (99.7–99.8) | 316 (315–316) |
| MHA, flattened tokens (explicit) | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 23.2 (23.2–23.2) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.8 (1.8–1.8) | 2.3 (2.3–2.3) | 29.9 (29.2–29.9) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.5 (1.5–1.6) | 1.9 (1.9–1.9) | 24.1 (23.3–24.1) | OOM | skip |
| MHLA, flattened tokens | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 2.0 (2.0–2.0) | 4.2 (4.2–4.2) | 7.2 (7.2–7.2) |
| CLA (elu, bmm) | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 3.7 (3.7–3.7) | 6.3 (6.3–6.3) |
| CLA conv backend | 1.8 (1.8–1.8) | 1.9 (1.9–1.9) | 2.1 (2.1–2.2) | 3.9 (3.9–4.0) | 6.5 (6.5–6.5) |
| KVT top-100, flattened | 1.8 (1.7–1.8) | 5.2 (5.2–5.2) | 61.2 (61.2–61.2) | OOM | skip |
| ConvNN k=9, flattened | 2.1 (2.1–2.1) | 4.5 (4.5–4.5) | 34.8 (34.2–35.2) | 148 (148–148) | OOM |
| ConvNN sampled 32, flattened | 2.6 (2.6–2.6) | 2.6 (2.6–2.7) | 9.1 (9.1–9.1) | 19.9 (19.9–20.1) | 35.5 (35.5–35.5) |
| ConvNN fast k=9, flattened | 2.5 (2.4–2.5) | 3.7 (3.7–3.7) | 31.4 (31.4–31.4) | 142 (142–142) | OOM |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 544 | 966 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 583 | 1032 |
| CLA (elu, bmm) | 21 | 63 | 244 | 547 | 968 |
| CLA conv backend | 21 | 63 | 244 | 547 | 968 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | 21098 | OOM |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 2236 | 3974 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | 21098 | OOM |
