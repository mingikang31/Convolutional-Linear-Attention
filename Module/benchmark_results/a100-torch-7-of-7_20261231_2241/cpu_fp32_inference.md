**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.16.0+cu132, fp32. forward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 4.4 (4.3–4.5) | 11.8 (11.8–12.5) | 95.7 (93.6–96.5) |
| CLA (elu, bmm) | 4.6 (4.6–5.0) | 10.6 (10.4–11.9) | 79.0 (77.1–80.3) |
| CLA conv backend | 5.0 (5.0–5.1) | 11.0 (10.9–11.1) | 78.8 (75.7–80.2) |
| CLA dynamic kernel 3 | 6.1 (5.4–7.7) | 33.5 (33.4–33.7) | 137 (136–141) |
| FLICK linear (1 summary) | 5.0 (5.0–5.3) | 11.5 (11.1–11.6) | 83.6 (82.4–83.7) |
| FLICK regional k=2 | 8.3 (7.8–8.8) | 15.9 (15.9–16.1) | 147 (142–147) |
| FLICK conv readout k=3, K/V pooled to 8 | 7.5 (6.8–8.2) | 14.5 (13.8–14.5) | 85.1 (82.1–88.0) |
| FLICK static conv k=3 (control) | 2.6 (2.5–3.9) | 5.9 (5.4–6.0) | 39.8 (39.6–41.3) |
