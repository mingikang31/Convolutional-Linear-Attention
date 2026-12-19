**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, bf16. forward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 0.4 (0.4–0.4) | 0.4 (0.4–0.4) | 0.7 (0.7–0.7) | 3.9 (3.8–3.9) | 8.9 (8.9–11.2) |
| MHA, flattened tokens (explicit) | 0.6 (0.6–0.6) | 0.8 (0.8–0.8) | 10.1 (10.1–10.1) | 53.8 (53.8–53.8) | OOM |
| ConvMHA, channel-first (SDPA) | 0.6 (0.6–0.6) | 1.6 (1.6–1.6) | 21.4 (21.4–21.4) | 112 (112–112) | OOM |
| ConvMHA, channel-first (explicit) | 0.6 (0.6–0.6) | 0.8 (0.8–0.8) | 10.3 (10.3–10.3) | 53.8 (53.8–53.8) | OOM |
| MHLA, flattened tokens | 0.7 (0.7–0.8) | 0.7 (0.7–0.7) | 1.4 (1.4–1.4) | 3.0 (3.0–3.0) | 5.2 (5.2–5.2) |
| CLA (elu, bmm) | 0.7 (0.7–0.7) | 0.7 (0.7–0.8) | 1.3 (1.3–1.3) | 2.8 (2.8–2.8) | 4.8 (4.8–4.8) |
| CLA conv backend | 0.7 (0.7–0.7) | 0.8 (0.8–0.8) | 1.4 (1.4–1.4) | 2.8 (2.8–2.8) | 4.8 (4.8–4.9) |
| KVT top-100, flattened | 0.6 (0.6–0.7) | 2.7 (2.7–2.7) | 30.3 (30.3–30.3) | OOM | skip |
| ConvNN k=9, flattened | 0.8 (0.8–0.8) | 1.7 (1.7–1.7) | 12.9 (12.9–12.9) | 59.9 (59.9–60.2) | 177 (177–177) |
| ConvNN sampled 32, flattened | 1.1 (1.1–1.1) | 1.1 (1.1–1.1) | 2.7 (2.7–2.8) | 5.8 (5.8–5.8) | 10.1 (10.1–10.1) |
| ConvNN fast k=9, flattened | 0.8 (0.8–0.8) | 1.4 (1.4–1.4) | 11.8 (11.8–11.8) | 58.0 (57.9–58.0) | 174 (174–174) |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 12 | 21 | 58 | 128 | 226 |
| MHA, flattened tokens (explicit) | 29 | 331 | 5161 | 26011 | OOM |
| ConvMHA, channel-first (SDPA) | 29 | 315 | 4713 | 23563 | OOM |
| ConvMHA, channel-first (explicit) | 29 | 331 | 5161 | 26011 | OOM |
| MHLA, flattened tokens | 15 | 33 | 106 | 226 | 395 |
| CLA (elu, bmm) | 16 | 35 | 122 | 274 | 485 |
| CLA conv backend | 16 | 35 | 122 | 275 | 485 |
| KVT top-100, flattened | 39 | 484 | 7309 | OOM | skip |
| ConvNN k=9, flattened | 27 | 152 | 2089 | 10459 | 32929 |
| ConvNN sampled 32, flattened | 34 | 134 | 532 | 1196 | 2125 |
| ConvNN fast k=9, flattened | 18 | 139 | 2089 | 10459 | 32929 |
