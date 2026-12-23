**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, bf16. forward + backward time in ms, C = 256, 8 heads, batch 16; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.5 (1.5–1.5) | 1.7 (1.7–1.7) | 10.5 (10.1–12.6) | 42.6 (42.6–42.6) | 124 (124–124) |
| MHA, flattened tokens (explicit) | 2.4 (2.4–2.4) | 8.3 (8.3–8.3) | OOM | skip | skip |
| ConvMHA, channel-first (SDPA) | 1.7 (1.7–1.8) | 1.6 (1.6–1.7) | 10.3 (10.3–10.3) | 43.2 (43.2–43.2) | 125 (125–125) |
| ConvMHA, channel-first (explicit) | 2.4 (2.4–2.4) | 8.1 (8.1–8.1) | 112 (112–112) | OOM | skip |
| MHLA, flattened tokens | 2.6 (2.6–2.7) | 2.7 (2.7–2.7) | 10.1 (10.1–10.1) | 22.4 (22.4–22.4) | 39.1 (39.1–39.2) |
| CLA (elu, bmm) | 2.7 (2.7–2.7) | 2.6 (2.6–2.7) | 8.7 (8.7–8.7) | 19.3 (19.3–19.3) | 33.4 (33.4–33.4) |
| CLA conv backend | 2.7 (2.6–2.7) | 3.3 (3.3–3.3) | 8.6 (8.6–8.6) | 17.2 (17.2–17.2) | 28.6 (28.6–28.6) |
| KVT top-100, flattened | 2.4 (2.4–2.4) | 17.0 (17.0–17.0) | 218 (218–218) | OOM | skip |
| ConvNN k=9, flattened | 3.4 (3.4–3.4) | 15.9 (15.7–16.0) | 107 (107–107) | OOM | skip |
| ConvNN sampled 32, flattened | 3.8 (3.7–3.8) | 18.9 (18.8–18.9) | 145 (144–146) | 538 (538–540) | 1173 (1167–1177) |
| ConvNN fast k=9, flattened | 2.8 (2.8–2.9) | 10.6 (10.6–10.6) | 85.3 (85.3–85.3) | OOM | skip |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 37 | 139 | 550 | 1235 | 2194 |
| MHA, flattened tokens (explicit) | 150 | 2130 | OOM | skip | skip |
| ConvMHA, channel-first (SDPA) | 39 | 147 | 582 | 1307 | 2322 |
| ConvMHA, channel-first (explicit) | 148 | 2122 | 33058 | OOM | skip |
| MHLA, flattened tokens | 64 | 228 | 905 | 2032 | 3611 |
| CLA (elu, bmm) | 59 | 228 | 905 | 2032 | 3611 |
| CLA conv backend | 59 | 228 | 905 | 2032 | 3611 |
| KVT top-100, flattened | 168 | 2250 | 35106 | OOM | skip |
| ConvNN k=9, flattened | 188 | 768 | 8578 | OOM | skip |
| ConvNN sampled 32, flattened | 223 | 884 | 3527 | 7933 | 14099 |
| ConvNN fast k=9, flattened | 142 | 610 | 8578 | OOM | skip |
