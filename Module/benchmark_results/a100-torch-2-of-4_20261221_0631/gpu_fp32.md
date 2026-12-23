**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.4 (1.4–1.5) | 2.6 (2.6–2.6) | 21.8 (21.7–22.3) | 103 (103–103) | 320 (319–320) |
| MHA, flattened tokens (explicit) | 1.9 (1.9–1.9) | 4.2 (4.2–4.2) | 50.0 (50.0–50.0) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.3 (1.3–1.3) | 2.4 (2.4–2.4) | 22.0 (21.9–22.0) | 103 (103–103) | 322 (322–322) |
| ConvMHA, channel-first (explicit) | 1.7 (1.7–1.7) | 4.4 (4.4–4.4) | 50.0 (50.0–50.0) | OOM | skip |
| MHLA, flattened tokens | 2.2 (2.2–2.2) | 2.2 (2.2–2.2) | 4.6 (4.6–4.6) | 10.0 (10.0–10.0) | 17.3 (17.3–17.3) |
| CLA (elu, bmm) | 2.1 (2.1–2.1) | 2.1 (2.1–2.1) | 4.7 (4.7–4.7) | 10.0 (10.0–10.0) | 17.4 (17.4–17.4) |
| CLA conv backend | 2.0 (2.0–2.0) | 2.0 (2.0–2.0) | 4.4 (4.4–4.4) | 8.7 (8.7–8.7) | 14.9 (14.9–14.9) |
| KVT top-100, flattened | 1.9 (1.9–2.0) | 7.5 (7.5–7.5) | 87.7 (87.7–87.7) | OOM | skip |
| ConvNN k=9, flattened | 2.5 (2.4–2.5) | 5.8 (5.8–5.8) | 48.7 (48.7–49.4) | 214 (214–214) | OOM |
| ConvNN sampled 32, flattened | 2.8 (2.8–2.8) | 3.2 (3.2–3.2) | 11.8 (11.8–11.8) | 24.8 (24.8–24.9) | 43.1 (43.1–43.2) |
| ConvNN fast k=9, flattened | 2.4 (2.4–2.4) | 5.1 (5.1–5.1) | 45.9 (45.9–45.9) | 208 (207–208) | OOM |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 544 | 966 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 15 | 54 | 211 | 472 | 838 |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 583 | 1032 |
| CLA (elu, bmm) | 21 | 63 | 244 | 547 | 968 |
| CLA conv backend | 21 | 63 | 244 | 547 | 968 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | 21098 | OOM |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 2236 | 3974 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | 21098 | OOM |
