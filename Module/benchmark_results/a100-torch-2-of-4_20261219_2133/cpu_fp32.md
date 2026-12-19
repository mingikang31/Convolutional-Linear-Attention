**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.15.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 8.2 (8.2–8.3) | 33.7 (32.5–38.1) | 245 (245–250) |
| MHA, flattened tokens (explicit) | 7.8 (7.4–7.9) | 143 (141–152) | 2090 (2052–2121) |
| ConvMHA, channel-first (SDPA) | 12.6 (12.3–13.8) | 163 (155–183) | 2014 (1923–2211) |
| ConvMHA, channel-first (explicit) | 10.4 (10.2–10.7) | 150 (141–156) | 1892 (1801–1939) |
| MHLA, flattened tokens | 8.3 (7.4–10.1) | 24.7 (24.7–26.4) | 125 (124–138) |
| CLA (elu, bmm) | 12.2 (11.5–12.7) | 30.2 (29.9–30.2) | 119 (116–121) |
| CLA conv backend | 15.2 (13.8–25.3) | 34.5 (33.2–36.1) | 96.4 (94.8–102.0) |
| KVT top-100, flattened | 19.9 (19.4–21.5) | 328 (317–328) | 4358 (4318–4571) |
| ConvNN k=9, flattened | 21.6 (19.7–25.5) | 200 (198–216) | 2116 (2085–2160) |
| ConvNN sampled 32, flattened | 19.2 (17.9–19.8) | 110 (107–137) | 468 (466–475) |
