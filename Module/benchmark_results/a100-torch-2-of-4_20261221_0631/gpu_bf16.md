**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, bf16. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.6 (1.6–1.6) | 1.6 (1.6–1.6) | 3.4 (2.8–3.5) | 11.1 (11.1–11.1) | 31.4 (31.4–31.4) |
| MHA, flattened tokens (explicit) | 2.3 (2.3–2.3) | 2.4 (2.4–2.4) | 28.4 (28.3–28.4) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.7 (1.7–1.7) | 1.7 (1.7–1.7) | 2.9 (2.9–2.9) | 11.2 (11.2–11.2) | 31.8 (31.8–31.8) |
| ConvMHA, channel-first (explicit) | 2.3 (2.3–2.3) | 2.3 (2.3–2.3) | 28.3 (28.2–28.3) | OOM | skip |
| MHLA, flattened tokens | 2.6 (2.6–2.7) | 2.6 (2.6–2.6) | 3.5 (3.5–3.5) | 7.6 (7.6–7.6) | 13.1 (13.1–13.2) |
| CLA (elu, bmm) | 2.7 (2.6–2.7) | 2.6 (2.6–2.6) | 3.2 (3.2–3.2) | 6.8 (6.8–6.9) | 11.9 (11.9–11.9) |
| CLA conv backend | 2.6 (2.6–2.6) | 2.6 (2.6–2.6) | 3.4 (3.4–3.4) | 5.5 (5.5–5.6) | 9.4 (9.4–9.4) |
| KVT top-100, flattened | 2.3 (2.3–2.3) | 4.5 (4.5–4.5) | 53.2 (53.2–53.2) | OOM | skip |
| ConvNN k=9, flattened | 2.8 (2.7–2.9) | 4.3 (4.3–4.3) | 26.1 (25.6–26.2) | 101 (101–101) | OOM |
| ConvNN sampled 32, flattened | 3.4 (3.4–3.4) | 5.2 (5.1–5.4) | 36.7 (36.7–37.4) | 134 (134–136) | 293 (292–293) |
| ConvNN fast k=9, flattened | 3.0 (2.9–3.0) | 3.0 (3.0–3.1) | 20.2 (20.2–20.2) | 87.8 (87.8–87.8) | OOM |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 17 | 37 | 139 | 312 | 550 |
| MHA, flattened tokens (explicit) | 39 | 534 | 8274 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 11 | 39 | 147 | 330 | 582 |
| ConvMHA, channel-first (explicit) | 39 | 532 | 8266 | OOM | skip |
| MHLA, flattened tokens | 24 | 63 | 228 | 512 | 905 |
| CLA (elu, bmm) | 22 | 59 | 228 | 512 | 905 |
| CLA conv backend | 21 | 59 | 228 | 512 | 905 |
| KVT top-100, flattened | 46 | 564 | 8778 | OOM | skip |
| ConvNN k=9, flattened | 49 | 200 | 2146 | 10586 | OOM |
| ConvNN sampled 32, flattened | 58 | 223 | 883 | 1985 | 3527 |
| ConvNN fast k=9, flattened | 37 | 155 | 2146 | 10586 | OOM |
