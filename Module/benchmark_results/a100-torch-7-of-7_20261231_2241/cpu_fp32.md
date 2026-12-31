**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.16.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 32.2 (26.3–34.4) | 47.9 (43.6–53.5) | 296 (295–311) |
| CLA (elu, bmm) | 14.2 (13.8–14.4) | 43.2 (43.0–51.7) | 186 (184–188) |
| CLA conv backend | 15.5 (15.0–15.6) | 34.7 (34.5–35.1) | 186 (181–193) |
| CLA dynamic kernel 3 | 25.6 (23.4–26.7) | 66.2 (64.4–67.5) | 307 (306–311) |
| FLICK linear (1 summary) | 15.0 (14.5–15.1) | 31.8 (31.3–31.9) | 148 (148–152) |
| FLICK regional k=2 | 18.6 (18.6–18.9) | 39.2 (37.1–39.5) | 195 (182–207) |
| FLICK conv readout k=3, K/V pooled to 8 | 20.5 (20.4–20.7) | 35.0 (34.6–36.4) | 169 (165–173) |
| FLICK static conv k=3 (control) | 8.7 (8.4–8.8) | 19.5 (19.1–19.6) | 94.0 (93.4–94.2) |
