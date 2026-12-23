**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.15.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 8.5 (8.4–10.0) | 40.1 (38.8–40.8) | 255 (247–257) |
| MHA, flattened tokens (explicit) | 10.7 (8.1–10.9) | 156 (154–161) | 1941 (1853–1995) |
| ConvMHA, channel-first (SDPA) | 10.0 (9.1–11.3) | 57.3 (48.8–107.4) | 290 (281–323) |
| ConvMHA, channel-first (explicit) | 9.8 (9.4–9.9) | 144 (142–148) | 2016 (1867–2131) |
| MHLA, flattened tokens | 8.3 (8.1–9.2) | 19.0 (18.9–19.1) | 111 (107–118) |
| CLA (elu, bmm) | 10.9 (10.9–11.4) | 22.7 (22.7–26.5) | 111 (111–122) |
| CLA conv backend | 11.5 (10.8–12.7) | 27.5 (26.4–46.5) | 102 (95–109) |
| KVT top-100, flattened | 10.7 (10.3–10.7) | 219 (215–230) | 4489 (4389–4584) |
| ConvNN k=9, flattened | 13.6 (13.5–13.7) | 122 (120–138) | 2038 (2030–2044) |
| ConvNN sampled 32, flattened | 12.8 (12.4–13.1) | 57.3 (51.2–79.4) | 471 (470–486) |
