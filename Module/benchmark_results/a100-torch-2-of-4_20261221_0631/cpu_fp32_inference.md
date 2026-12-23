**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.15.0+cu132, fp32. forward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 8.0 (7.5–8.2) | 19.3 (17.6–19.8) | 82.2 (82.0–83.2) |
| MHA, flattened tokens (explicit) | 2.6 (2.6–3.9) | 77.7 (76.2–78.4) | 919 (915–919) |
| ConvMHA, channel-first (SDPA) | 3.0 (2.7–3.3) | 10.6 (9.3–12.9) | 90.8 (87.2–117.3) |
| ConvMHA, channel-first (explicit) | 2.7 (2.6–5.1) | 77.0 (76.2–80.5) | 951 (931–958) |
| MHLA, flattened tokens | 2.7 (2.7–2.8) | 19.0 (19.0–19.3) | 61.6 (61.5–78.0) |
| CLA (elu, bmm) | 3.2 (3.2–3.8) | 13.1 (12.3–15.3) | 65.2 (63.9–65.4) |
| CLA conv backend | 4.2 (4.1–4.8) | 19.1 (18.5–20.9) | 68.8 (67.1–70.0) |
| KVT top-100, flattened | 20.4 (18.7–20.7) | 221 (219–224) | 2691 (2616–2738) |
| ConvNN k=9, flattened | 4.1 (4.1–4.1) | 115 (114–128) | 1026 (1014–1041) |
| ConvNN sampled 32, flattened | 6.4 (6.2–6.5) | 71.4 (68.8–71.8) | 276 (274–283) |
