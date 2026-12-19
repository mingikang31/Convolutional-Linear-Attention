**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.15.0+cu132, fp32. forward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 8.2 (7.6–9.4) | 19.6 (19.4–29.5) | 79.6 (79.6–80.0) |
| MHA, flattened tokens (explicit) | 2.5 (2.5–2.6) | 73.8 (70.0–96.4) | 930 (882–941) |
| ConvMHA, channel-first (SDPA) | 3.4 (3.2–3.7) | 83.3 (77.9–86.1) | 1100 (1099–1103) |
| ConvMHA, channel-first (explicit) | 3.0 (3.0–3.1) | 68.5 (68.3–81.1) | 883 (865–891) |
| MHLA, flattened tokens | 2.4 (2.4–2.4) | 7.0 (7.0–7.0) | 46.7 (46.0–53.7) |
| CLA (elu, bmm) | 2.6 (2.6–3.9) | 8.7 (8.6–9.3) | 55.9 (53.8–58.2) |
| CLA conv backend | 3.2 (3.2–3.7) | 6.9 (6.2–8.5) | 57.3 (56.5–62.9) |
| KVT top-100, flattened | 6.7 (6.6–7.4) | 189 (189–201) | 2687 (2679–2761) |
| ConvNN k=9, flattened | 4.3 (4.1–4.4) | 113 (108–135) | 1045 (1044–1045) |
| ConvNN sampled 32, flattened | 5.6 (5.5–5.8) | 68.8 (66.4–75.5) | 255 (248–257) |
