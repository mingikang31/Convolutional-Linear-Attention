### gpu_fp32

**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.3 (1.3–1.4) | 2.6 (2.6–2.6) | 21.8 (21.7–21.8) | 103 (103–103) | 319 (319–320) |
| MHA, flattened tokens (explicit) | 1.9 (1.9–1.9) | 4.2 (4.2–4.2) | 50.0 (50.0–50.0) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.8 (1.8–1.8) | 4.8 (4.8–4.8) | 55.5 (55.5–56.1) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.7 (1.7–1.7) | 4.4 (4.4–4.4) | 49.9 (49.9–50.2) | OOM | skip |
| MHLA, flattened tokens | 2.2 (2.2–2.2) | 2.2 (2.2–2.2) | 4.6 (4.6–4.6) | 10.0 (10.0–10.0) | 17.3 (17.3–17.4) |
| CLA (elu, bmm) | 2.1 (2.1–2.1) | 2.1 (2.1–2.2) | 4.6 (4.6–4.6) | 10.1 (10.1–10.1) | 17.5 (17.5–17.5) |
| CLA conv backend | 2.0 (2.0–2.0) | 2.1 (2.1–2.1) | 4.3 (4.3–4.3) | 8.7 (8.7–8.7) | 14.9 (14.9–14.9) |
| KVT top-100, flattened | 2.0 (2.0–2.0) | 7.5 (7.5–7.5) | 87.7 (87.7–87.7) | OOM | skip |
| ConvNN k=9, flattened | 2.4 (2.4–2.5) | 5.8 (5.8–5.8) | 48.7 (48.7–49.4) | 214 (214–214) | OOM |
| ConvNN sampled 32, flattened | 2.9 (2.9–3.0) | 3.2 (3.2–3.2) | 11.8 (11.8–11.8) | 24.8 (24.8–24.8) | 43.1 (43.1–43.2) |
| ConvNN fast k=9, flattened | 2.5 (2.5–2.5) | 5.1 (5.1–5.1) | 45.9 (45.9–45.9) | 208 (207–208) | OOM |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 544 | 966 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 583 | 1032 |
| CLA (elu, bmm) | 21 | 63 | 244 | 547 | 968 |
| CLA conv backend | 21 | 63 | 244 | 547 | 968 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | 21098 | OOM |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 2236 | 3974 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | 21098 | OOM |

### gpu_tf32

**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, fp32, TF32 on. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.4 (1.2–1.4) | 2.2 (2.2–2.3) | 20.3 (20.3–20.3) | 99.7 (99.7–99.8) | 316 (315–316) |
| MHA, flattened tokens (explicit) | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 23.2 (23.2–23.2) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.8 (1.8–1.8) | 2.3 (2.3–2.3) | 29.9 (29.2–29.9) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.5 (1.5–1.6) | 1.9 (1.9–1.9) | 24.1 (23.3–24.1) | OOM | skip |
| MHLA, flattened tokens | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 2.0 (2.0–2.0) | 4.2 (4.2–4.2) | 7.2 (7.2–7.2) |
| CLA (elu, bmm) | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 3.7 (3.7–3.7) | 6.3 (6.3–6.3) |
| CLA conv backend | 1.8 (1.8–1.8) | 1.9 (1.9–1.9) | 2.1 (2.1–2.2) | 3.9 (3.9–4.0) | 6.5 (6.5–6.5) |
| KVT top-100, flattened | 1.8 (1.7–1.8) | 5.2 (5.2–5.2) | 61.2 (61.2–61.2) | OOM | skip |
| ConvNN k=9, flattened | 2.1 (2.1–2.1) | 4.5 (4.5–4.5) | 34.8 (34.2–35.2) | 148 (148–148) | OOM |
| ConvNN sampled 32, flattened | 2.6 (2.6–2.6) | 2.6 (2.6–2.7) | 9.1 (9.1–9.1) | 19.9 (19.9–20.1) | 35.5 (35.5–35.5) |
| ConvNN fast k=9, flattened | 2.5 (2.4–2.5) | 3.7 (3.7–3.7) | 31.4 (31.4–31.4) | 142 (142–142) | OOM |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 544 | 966 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 583 | 1032 |
| CLA (elu, bmm) | 21 | 63 | 244 | 547 | 968 |
| CLA conv backend | 21 | 63 | 244 | 547 | 968 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | 21098 | OOM |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 2236 | 3974 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | 21098 | OOM |

### gpu_bf16

**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, bf16. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.4 (1.4–1.4) | 1.4 (1.4–1.4) | 3.5 (3.5–3.5) | 11.1 (11.1–11.6) | 31.4 (31.4–31.4) |
| MHA, flattened tokens (explicit) | 2.2 (2.2–2.2) | 2.3 (2.3–2.3) | 28.4 (28.3–28.4) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 2.2 (2.2–2.2) | 4.4 (4.4–4.4) | 56.4 (56.4–56.5) | OOM | skip |
| ConvMHA, channel-first (explicit) | 2.1 (2.1–2.2) | 2.3 (2.3–2.3) | 28.8 (28.1–28.9) | OOM | skip |
| MHLA, flattened tokens | 2.5 (2.5–2.5) | 2.5 (2.5–2.5) | 3.5 (3.5–3.5) | 7.6 (7.6–7.6) | 13.1 (13.1–13.2) |
| CLA (elu, bmm) | 2.6 (2.6–2.6) | 2.6 (2.5–2.6) | 3.2 (3.2–3.2) | 6.8 (6.8–6.8) | 11.9 (11.9–11.9) |
| CLA conv backend | 2.5 (2.4–2.5) | 2.5 (2.5–2.6) | 3.1 (3.1–3.1) | 5.6 (5.5–5.6) | 9.4 (9.4–9.4) |
| KVT top-100, flattened | 2.2 (2.2–2.2) | 4.5 (4.5–4.5) | 53.2 (53.2–53.2) | OOM | skip |
| ConvNN k=9, flattened | 2.7 (2.7–2.7) | 4.3 (4.3–4.3) | 26.1 (25.6–26.2) | 101 (101–101) | OOM |
| ConvNN sampled 32, flattened | 3.3 (3.2–3.4) | 5.1 (5.1–5.2) | 36.8 (36.7–37.4) | 135 (134–136) | 293 (292–293) |
| ConvNN fast k=9, flattened | 2.8 (2.8–2.8) | 3.0 (3.0–3.0) | 20.2 (20.2–20.2) | 87.8 (87.8–87.9) | OOM |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 17 | 37 | 139 | 312 | 550 |
| MHA, flattened tokens (explicit) | 39 | 534 | 8274 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 39 | 532 | 8266 | OOM | skip |
| MHLA, flattened tokens | 24 | 63 | 228 | 512 | 905 |
| CLA (elu, bmm) | 22 | 59 | 228 | 512 | 905 |
| CLA conv backend | 21 | 59 | 228 | 512 | 905 |
| KVT top-100, flattened | 46 | 564 | 8778 | OOM | skip |
| ConvNN k=9, flattened | 49 | 200 | 2146 | 10586 | OOM |
| ConvNN sampled 32, flattened | 58 | 223 | 883 | 1985 | 3527 |
| ConvNN fast k=9, flattened | 37 | 155 | 2146 | 10586 | OOM |

### gpu_bf16_inference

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

### gpu_bf16_batch16

**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, bf16. forward + backward time in ms, C = 256, 8 heads, batch 16; median of 3 runs of 10 steps (min–max).

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=9,216 (96×96) | N=16,384 (128×128) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.5 (1.5–1.6) | 1.7 (1.7–1.7) | 10.1 (10.1–11.4) | 42.6 (42.6–42.6) | 124 (124–124) |
| MHA, flattened tokens (explicit) | 2.3 (2.3–2.4) | 8.3 (8.3–8.3) | OOM | skip | skip |
| ConvMHA, channel-first (SDPA) | 2.3 (2.3–2.3) | 15.0 (14.9–15.0) | 218 (218–219) | OOM | skip |
| ConvMHA, channel-first (explicit) | 2.3 (2.3–2.3) | 7.9 (7.9–7.9) | OOM | skip | skip |
| MHLA, flattened tokens | 2.4 (2.4–2.4) | 2.7 (2.7–2.7) | 10.1 (10.1–10.1) | 22.4 (22.4–22.6) | 39.2 (39.2–39.2) |
| CLA (elu, bmm) | 2.5 (2.5–2.5) | 2.4 (2.4–2.4) | 8.7 (8.7–8.7) | 19.3 (19.3–19.3) | 33.4 (33.4–33.4) |
| CLA conv backend | 2.4 (2.4–2.5) | 3.0 (3.0–3.0) | 8.6 (8.6–8.6) | 17.2 (17.2–17.2) | 28.7 (28.7–28.7) |
| KVT top-100, flattened | 2.1 (2.1–2.1) | 17.0 (17.0–17.0) | 218 (218–218) | OOM | skip |
| ConvNN k=9, flattened | 3.4 (3.4–3.4) | 15.9 (15.8–15.9) | 107 (107–107) | OOM | skip |
| ConvNN sampled 32, flattened | 3.8 (3.8–3.8) | 18.9 (18.9–19.1) | 145 (144–146) | 538 (538–540) | 1173 (1166–1178) |
| ConvNN fast k=9, flattened | 2.9 (2.9–2.9) | 10.6 (10.6–10.6) | 85.3 (85.3–85.3) | OOM | skip |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=9,216 | N=16,384 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 37 | 139 | 550 | 1235 | 2194 |
| MHA, flattened tokens (explicit) | 150 | 2130 | OOM | skip | skip |
| ConvMHA, channel-first (SDPA) | 154 | 2146 | 33154 | OOM | skip |
| ConvMHA, channel-first (explicit) | 148 | 2122 | OOM | skip | skip |
| MHLA, flattened tokens | 64 | 228 | 905 | 2032 | 3611 |
| CLA (elu, bmm) | 59 | 228 | 905 | 2032 | 3611 |
| CLA conv backend | 59 | 228 | 905 | 2032 | 3611 |
| KVT top-100, flattened | 168 | 2250 | 35106 | OOM | skip |
| ConvNN k=9, flattened | 188 | 768 | 8578 | OOM | skip |
| ConvNN sampled 32, flattened | 223 | 884 | 3527 | 7933 | 14099 |
| ConvNN fast k=9, flattened | 142 | 610 | 8578 | OOM | skip |

### cpu_fp32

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

### cpu_fp32_inference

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

### gpu_bf16_dims

**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, bf16. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 1D

| Layer | N=256 (256) | N=1,024 (1024) | N=4,096 (4096) | N=16,384 (16384) | N=65,536 (65536) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.6 (1.6–1.7) | 1.6 (1.6–1.6) | 3.5 (3.5–3.5) | 31.4 (31.4–31.4) | 469 (469–469) |
| MHA, flattened tokens (explicit) | 2.3 (2.3–2.3) | 2.4 (2.4–2.4) | 28.4 (28.4–28.4) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 2.3 (2.3–2.3) | 4.4 (4.4–4.4) | 56.5 (56.5–56.5) | OOM | skip |
| ConvMHA, channel-first (explicit) | 2.2 (2.2–2.2) | 2.3 (2.3–2.4) | 28.1 (28.1–28.1) | OOM | skip |
| MHLA, flattened tokens | 2.6 (2.6–2.6) | 2.6 (2.6–2.8) | 3.5 (3.5–3.5) | 13.1 (13.1–13.1) | 56.9 (56.9–56.9) |
| CLA (elu, bmm) | 2.6 (2.6–2.6) | 2.7 (2.7–2.7) | 3.2 (3.2–3.2) | 11.9 (11.9–11.9) | 46.9 (46.9–46.9) |
| CLA conv backend | 2.6 (2.6–2.6) | 2.6 (2.6–2.7) | 3.5 (3.5–3.5) | 9.4 (9.4–9.4) | 35.8 (35.8–35.8) |
| KVT top-100, flattened | 2.3 (2.3–2.3) | 4.5 (4.5–4.5) | 53.2 (53.2–53.2) | OOM | skip |
| ConvNN k=9, flattened | 2.9 (2.9–2.9) | 4.3 (4.3–4.3) | 25.6 (25.6–25.8) | OOM | skip |
| ConvNN sampled 32, flattened | 3.6 (3.5–3.8) | 5.1 (5.1–5.2) | 36.8 (36.7–37.4) | 293 (291–297) | 1547 (1545–1578) |
| ConvNN fast k=9, flattened | 3.0 (3.0–3.0) | 3.1 (3.1–3.2) | 20.2 (20.2–20.2) | OOM | skip |
| CLA relu | 2.6 (2.6–2.6) | 2.6 (2.6–2.7) | 3.2 (3.2–3.2) | 11.8 (11.8–11.8) | 46.1 (46.1–46.1) |
| CLA softmax feature map | 2.8 (2.8–2.9) | 2.9 (2.9–2.9) | 3.7 (3.7–3.7) | 13.9 (13.9–13.9) | 54.5 (54.5–54.5) |
| CLA focused | 3.9 (3.7–3.9) | 4.1 (4.0–4.2) | 4.6 (4.6–4.6) | 17.4 (17.3–17.4) | 67.7 (67.7–67.7) |
| CLA qkv kernel 3 | 2.8 (2.8–2.8) | 2.8 (2.8–2.9) | 3.6 (3.6–3.6) | 13.4 (13.4–13.4) | 52.0 (52.0–52.0) |
| CLA kv_stride 2 | 2.8 (2.7–2.8) | 2.7 (2.7–2.8) | 2.9 (2.9–3.0) | 10.0 (9.9–10.0) | 38.5 (38.5–38.5) |
| CLA local 3 | 3.0 (3.0–3.0) | 3.0 (3.0–3.1) | 3.5 (3.5–3.5) | 13.1 (13.1–13.1) | 51.5 (51.5–51.5) |
| CLA blocks 4 | 3.6 (3.6–3.7) | 4.0 (3.9–4.1) | 4.0 (3.9–4.0) | 9.7 (9.7–9.7) | 37.8 (37.8–37.8) |
| CLA blocks 4 + local 3 | 4.0 (4.0–4.0) | 4.1 (4.1–4.2) | 4.5 (4.3–4.6) | 10.9 (10.9–10.9) | 42.4 (42.4–42.4) |
| CLA causal (1D, chunked) | 3.8 (3.7–4.0) | 4.0 (3.9–4.0) | 4.3 (4.3–4.3) | 15.8 (15.8–15.8) | 62.2 (62.2–62.3) |

Peak GPU memory, 1D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=16,384 | N=65,536 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 17 | 37 | 139 | 550 | 2194 |
| MHA, flattened tokens (explicit) | 39 | 534 | 8274 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 39 | 532 | 8266 | OOM | skip |
| MHLA, flattened tokens | 24 | 63 | 228 | 905 | 3611 |
| CLA (elu, bmm) | 22 | 59 | 228 | 905 | 3611 |
| CLA conv backend | 21 | 59 | 228 | 905 | 3611 |
| KVT top-100, flattened | 46 | 564 | 8778 | OOM | skip |
| ConvNN k=9, flattened | 49 | 200 | 2146 | OOM | skip |
| ConvNN sampled 32, flattened | 58 | 223 | 883 | 3527 | 14099 |
| ConvNN fast k=9, flattened | 37 | 155 | 2146 | OOM | skip |
| CLA relu | 20 | 51 | 196 | 777 | 3099 |
| CLA softmax feature map | 22 | 59 | 228 | 905 | 3611 |
| CLA focused | 28 | 84 | 327 | 1301 | 5195 |
| CLA qkv kernel 3 | 25 | 63 | 233 | 908 | 3614 |
| CLA kv_stride 2 | 21 | 54 | 205 | 809 | 3224 |
| CLA local 3 | 22 | 61 | 236 | 937 | 3739 |
| CLA blocks 4 | 27 | 69 | 263 | 1038 | 4140 |
| CLA blocks 4 + local 3 | 27 | 69 | 263 | 1038 | 4140 |
| CLA causal (1D, chunked) | 33 | 95 | 374 | 1491 | 5954 |

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=16,384 (128×128) | N=65,536 (256×256) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.6 (1.6–1.6) | 1.6 (1.6–1.6) | 2.8 (2.8–2.8) | 31.4 (31.4–31.4) | 469 (469–469) |
| MHA, flattened tokens (explicit) | 2.3 (2.3–2.3) | 2.4 (2.4–2.4) | 28.4 (28.4–28.4) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 2.2 (2.2–2.3) | 4.4 (4.4–4.4) | 56.4 (56.4–56.5) | OOM | skip |
| ConvMHA, channel-first (explicit) | 2.3 (2.3–2.3) | 2.3 (2.3–2.3) | 28.1 (28.1–28.1) | OOM | skip |
| MHLA, flattened tokens | 2.7 (2.7–2.7) | 2.7 (2.7–2.7) | 3.5 (3.5–3.5) | 13.1 (13.1–13.1) | 56.9 (56.9–56.9) |
| CLA (elu, bmm) | 2.8 (2.8–2.8) | 2.8 (2.8–2.8) | 3.2 (3.2–3.2) | 11.9 (11.9–11.9) | 47.7 (47.7–47.7) |
| CLA conv backend | 2.5 (2.5–2.5) | 2.5 (2.5–2.5) | 3.7 (3.5–3.8) | 9.4 (9.4–9.4) | 36.6 (36.6–36.6) |
| KVT top-100, flattened | 2.2 (2.2–2.2) | 4.5 (4.5–4.5) | 53.2 (53.1–53.2) | OOM | skip |
| ConvNN k=9, flattened | 2.8 (2.8–2.8) | 4.3 (4.3–4.3) | 25.6 (25.6–25.9) | OOM | skip |
| ConvNN sampled 32, flattened | 3.5 (3.4–3.5) | 5.1 (5.1–5.2) | 36.9 (36.8–37.4) | 293 (291–297) | 1543 (1543–1580) |
| ConvNN fast k=9, flattened | 2.7 (2.7–3.0) | 3.0 (3.0–3.1) | 20.2 (20.2–20.6) | OOM | skip |
| CLA relu | 2.4 (2.4–2.5) | 2.5 (2.5–2.5) | 3.2 (3.2–3.2) | 11.8 (11.8–11.8) | 46.9 (46.9–46.9) |
| CLA softmax feature map | 2.9 (2.8–2.9) | 2.9 (2.8–2.9) | 3.7 (3.7–3.7) | 13.9 (13.9–13.9) | 55.3 (55.3–55.3) |
| CLA focused | 4.0 (3.8–4.0) | 3.9 (3.8–4.0) | 4.6 (4.6–4.6) | 17.4 (17.4–17.4) | 68.5 (68.5–68.5) |
| CLA qkv kernel 3 | 2.6 (2.6–2.7) | 2.7 (2.7–2.7) | 4.8 (4.8–4.8) | 14.8 (14.8–14.8) | 57.7 (57.7–57.7) |
| CLA kv_stride 2 | 2.5 (2.5–2.5) | 2.5 (2.5–2.5) | 2.6 (2.6–2.7) | 8.7 (8.7–8.7) | 34.2 (34.2–34.2) |
| CLA local 3 | 2.7 (2.7–2.7) | 2.7 (2.7–2.8) | 3.6 (3.6–3.6) | 13.3 (13.3–13.3) | 53.0 (53.0–53.0) |
| CLA blocks 4 | 3.8 (3.6–3.8) | 3.6 (3.6–3.6) | 3.6 (3.6–3.7) | 9.2 (9.2–9.2) | 36.4 (36.4–36.4) |
| CLA blocks 4 + local 3 | 3.9 (3.9–4.0) | 4.0 (4.0–4.0) | 3.9 (3.9–4.0) | 10.5 (10.5–10.5) | 41.7 (41.7–41.7) |
| CLA flattened to 1D | 2.6 (2.6–2.6) | 2.6 (2.6–2.6) | 3.2 (3.2–3.2) | 12.2 (12.2–12.2) | 47.8 (47.8–47.8) |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=16,384 | N=65,536 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 17 | 37 | 139 | 550 | 2194 |
| MHA, flattened tokens (explicit) | 39 | 534 | 8274 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 39 | 532 | 8266 | OOM | skip |
| MHLA, flattened tokens | 24 | 63 | 228 | 905 | 3611 |
| CLA (elu, bmm) | 22 | 59 | 228 | 905 | 3611 |
| CLA conv backend | 21 | 59 | 228 | 905 | 3611 |
| KVT top-100, flattened | 46 | 564 | 8778 | OOM | skip |
| ConvNN k=9, flattened | 49 | 200 | 2146 | OOM | skip |
| ConvNN sampled 32, flattened | 58 | 223 | 883 | 3527 | 14099 |
| ConvNN fast k=9, flattened | 37 | 155 | 2146 | OOM | skip |
| CLA relu | 20 | 51 | 196 | 777 | 3099 |
| CLA softmax feature map | 22 | 59 | 228 | 905 | 3611 |
| CLA focused | 28 | 84 | 327 | 1301 | 5195 |
| CLA qkv kernel 3 | 38 | 74 | 243 | 920 | 3626 |
| CLA kv_stride 2 | 22 | 54 | 195 | 763 | 3032 |
| CLA local 3 | 22 | 61 | 236 | 937 | 3739 |
| CLA blocks 4 | 35 | 83 | 301 | 1173 | 4659 |
| CLA blocks 4 + local 3 | 35 | 83 | 301 | 1173 | 4659 |
| CLA flattened to 1D | 22 | 61 | 236 | 937 | 3739 |

#### 3D

| Layer | N=256 (8×8×4) | N=1,024 (16×8×8) | N=4,096 (16×16×16) | N=16,384 (32×32×16) | N=65,536 (64×32×32) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.5 (1.5–1.5) | 1.5 (1.5–1.5) | 2.8 (2.8–2.8) | 31.4 (31.4–31.4) | 469 (469–469) |
| MHA, flattened tokens (explicit) | 1.9 (1.9–1.9) | 2.3 (2.3–2.3) | 28.4 (28.4–28.4) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 2.0 (2.0–2.0) | 4.4 (4.4–4.4) | 56.4 (56.4–56.5) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.9 (1.9–1.9) | 2.3 (2.3–2.3) | 28.1 (28.1–28.2) | OOM | skip |
| MHLA, flattened tokens | 2.2 (2.2–2.2) | 2.2 (2.2–2.2) | 3.5 (3.5–3.5) | 13.1 (13.1–13.2) | 56.9 (56.9–56.9) |
| CLA (elu, bmm) | 2.3 (2.3–2.3) | 2.3 (2.3–2.3) | 3.2 (3.2–3.2) | 11.7 (11.7–11.8) | 46.4 (46.4–46.4) |
| CLA conv backend | 2.5 (2.4–2.5) | 2.7 (2.6–2.7) | 3.1 (3.1–3.1) | 10.8 (10.8–10.8) | 37.9 (37.8–37.9) |
| KVT top-100, flattened | 2.0 (2.0–2.0) | 4.5 (4.5–4.5) | 53.2 (53.2–53.2) | OOM | skip |
| ConvNN k=9, flattened | 2.4 (2.4–2.4) | 4.3 (4.3–4.3) | 25.7 (25.7–25.9) | OOM | skip |
| ConvNN sampled 32, flattened | 2.9 (2.9–2.9) | 5.1 (5.1–5.1) | 36.9 (36.8–37.4) | 293 (291–297) | 1544 (1543–1582) |
| ConvNN fast k=9, flattened | 2.5 (2.5–2.5) | 3.0 (3.0–3.0) | 20.3 (20.2–20.6) | OOM | skip |
| CLA relu | 2.2 (2.2–2.3) | 2.3 (2.3–2.3) | 3.2 (3.2–3.2) | 11.6 (11.6–11.6) | 45.6 (45.6–45.7) |
| CLA softmax feature map | 2.5 (2.5–2.5) | 2.6 (2.6–2.6) | 3.7 (3.7–3.7) | 13.7 (13.7–13.7) | 54.0 (54.0–54.1) |
| CLA focused | 3.4 (3.3–3.4) | 3.5 (3.4–3.5) | 4.6 (4.6–4.6) | 17.2 (17.2–17.2) | 67.2 (67.2–67.2) |
| CLA qkv kernel 3 | 2.7 (2.6–2.7) | 2.7 (2.7–2.8) | 5.4 (5.4–5.4) | 19.7 (19.7–19.8) | 78.1 (78.1–78.3) |
| CLA kv_stride 2 | 2.6 (2.6–2.6) | 2.7 (2.6–2.7) | 2.7 (2.7–2.7) | 7.9 (7.9–7.9) | 30.4 (30.4–30.4) |
| CLA local 3 | 2.8 (2.8–2.8) | 2.8 (2.8–2.9) | 4.0 (4.0–4.0) | 14.8 (14.8–14.8) | 57.4 (57.4–57.5) |
| CLA blocks 4 | 3.6 (3.6–3.6) | 4.0 (3.9–4.0) | 3.7 (3.7–3.9) | 8.9 (8.9–8.9) | 34.8 (34.8–34.8) |
| CLA blocks 4 + local 3 | 3.9 (3.9–4.0) | 3.9 (3.9–3.9) | 4.0 (4.0–4.1) | 11.9 (11.9–11.9) | 45.9 (45.8–45.9) |
| CLA flattened to 1D | 2.3 (2.3–2.3) | 2.3 (2.3–2.4) | 3.2 (3.2–3.2) | 12.2 (12.1–12.2) | 47.8 (47.8–47.8) |

Peak GPU memory, 3D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=16,384 | N=65,536 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 17 | 37 | 139 | 550 | 2194 |
| MHA, flattened tokens (explicit) | 39 | 534 | 8274 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 39 | 532 | 8266 | OOM | skip |
| MHLA, flattened tokens | 24 | 63 | 228 | 905 | 3611 |
| CLA (elu, bmm) | 22 | 59 | 228 | 905 | 3611 |
| CLA conv backend | 21 | 59 | 228 | 905 | 3611 |
| KVT top-100, flattened | 46 | 564 | 8778 | OOM | skip |
| ConvNN k=9, flattened | 49 | 200 | 2146 | OOM | skip |
| ConvNN sampled 32, flattened | 58 | 223 | 883 | 3527 | 14099 |
| ConvNN fast k=9, flattened | 37 | 155 | 2146 | OOM | skip |
| CLA relu | 20 | 51 | 196 | 777 | 3099 |
| CLA softmax feature map | 22 | 59 | 228 | 905 | 3611 |
| CLA focused | 28 | 84 | 327 | 1301 | 5195 |
| CLA qkv kernel 3 | 72 | 109 | 278 | 954 | 3660 |
| CLA kv_stride 2 | 27 | 57 | 194 | 744 | 2940 |
| CLA local 3 | 22 | 61 | 236 | 937 | 3739 |
| CLA blocks 4 | 60 | 108 | 326 | 1197 | 4683 |
| CLA blocks 4 + local 3 | 60 | 108 | 326 | 1197 | 4683 |
| CLA flattened to 1D | 22 | 61 | 236 | 937 | 3739 |

### gpu_fp32_dims

**NVIDIA A100-SXM4-40GB (cuda)**, PyTorch 2.15.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 10 steps (min–max).

#### 1D

| Layer | N=256 (256) | N=1,024 (1024) | N=4,096 (4096) | N=16,384 (16384) | N=65,536 (65536) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.2 (1.2–1.3) | 2.6 (2.5–2.6) | 21.8 (21.8–22.4) | 319 (319–320) | 4966 (4966–4968) |
| MHA, flattened tokens (explicit) | 1.6 (1.6–1.6) | 4.2 (4.2–4.2) | 50.0 (50.0–50.0) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.7 (1.6–1.7) | 4.8 (4.8–4.8) | 55.6 (55.6–55.6) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.6 (1.6–1.6) | 4.4 (4.4–4.4) | 49.9 (49.9–49.9) | OOM | skip |
| MHLA, flattened tokens | 1.8 (1.8–1.8) | 1.9 (1.9–1.9) | 4.6 (4.6–4.6) | 17.4 (17.4–17.4) | 76.7 (76.6–76.9) |
| CLA (elu, bmm) | 2.0 (2.0–2.1) | 2.0 (2.0–2.0) | 4.7 (4.7–4.7) | 17.5 (17.5–17.5) | 68.0 (68.0–68.0) |
| CLA conv backend | 1.9 (1.9–1.9) | 2.0 (2.0–2.0) | 4.3 (4.3–4.3) | 15.0 (14.9–15.0) | 56.8 (56.8–56.8) |
| KVT top-100, flattened | 1.7 (1.7–1.7) | 7.5 (7.4–7.5) | 87.7 (87.7–87.7) | OOM | skip |
| ConvNN k=9, flattened | 2.0 (2.0–2.0) | 5.8 (5.8–5.8) | 48.7 (48.7–49.4) | OOM | skip |
| ConvNN sampled 32, flattened | 2.5 (2.5–2.5) | 3.1 (3.1–3.1) | 11.8 (11.7–11.8) | 43.1 (43.1–43.2) | 194 (194–194) |
| ConvNN fast k=9, flattened | 2.1 (2.0–2.1) | 5.1 (5.1–5.1) | 45.9 (45.9–45.9) | OOM | skip |
| CLA relu | 1.7 (1.7–1.7) | 1.8 (1.8–1.9) | 4.6 (4.6–4.6) | 17.4 (17.4–17.4) | 67.1 (67.1–67.1) |
| CLA softmax feature map | 2.0 (2.0–2.0) | 2.1 (2.0–2.1) | 5.2 (5.2–5.2) | 19.5 (19.5–19.5) | 75.6 (75.6–75.6) |
| CLA focused | 2.8 (2.7–2.8) | 2.8 (2.8–2.8) | 6.0 (6.0–6.0) | 22.9 (22.9–22.9) | 88.7 (88.7–88.7) |
| CLA qkv kernel 3 | 1.8 (1.8–1.8) | 2.2 (2.2–2.2) | 7.2 (7.2–7.2) | 26.9 (26.9–26.9) | 105 (105–105) |
| CLA kv_stride 2 | 1.8 (1.8–1.8) | 1.8 (1.8–1.8) | 4.0 (4.0–4.0) | 15.1 (15.0–15.1) | 58.3 (58.3–58.3) |
| CLA local 3 | 2.0 (2.0–2.0) | 2.0 (2.0–2.1) | 5.0 (5.0–5.0) | 18.9 (18.9–18.9) | 73.4 (73.4–73.4) |
| CLA blocks 4 | 2.6 (2.6–2.6) | 2.6 (2.6–2.7) | 4.2 (4.2–4.2) | 15.3 (15.3–15.3) | 58.8 (58.8–58.8) |
| CLA blocks 4 + local 3 | 2.8 (2.8–2.8) | 2.8 (2.8–2.8) | 4.6 (4.5–4.6) | 16.7 (16.7–16.7) | 64.3 (64.3–64.4) |
| CLA causal (1D, chunked) | 2.7 (2.7–2.7) | 2.7 (2.7–2.7) | 5.7 (5.7–5.7) | 21.5 (21.5–21.5) | 83.9 (83.9–84.0) |

Peak GPU memory, 1D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=16,384 | N=65,536 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 966 | 3859 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 1032 | 4122 |
| CLA (elu, bmm) | 21 | 63 | 244 | 968 | 3866 |
| CLA conv backend | 21 | 63 | 244 | 968 | 3866 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | OOM | skip |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 3974 | 15891 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | OOM | skip |
| CLA relu | 20 | 51 | 196 | 776 | 3098 |
| CLA softmax feature map | 22 | 63 | 244 | 968 | 3866 |
| CLA focused | 28 | 83 | 327 | 1300 | 5194 |
| CLA qkv kernel 3 | 24 | 66 | 247 | 971 | 3869 |
| CLA kv_stride 2 | 20 | 55 | 212 | 841 | 3351 |
| CLA local 3 | 22 | 67 | 260 | 1032 | 4122 |
| CLA blocks 4 | 24 | 64 | 245 | 969 | 3867 |
| CLA blocks 4 + local 3 | 24 | 68 | 261 | 1033 | 4123 |
| CLA causal (1D, chunked) | 30 | 87 | 342 | 1363 | 5442 |

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) | N=16,384 (128×128) | N=65,536 (256×256) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.1 (1.1–1.1) | 2.1 (2.1–2.1) | 21.8 (21.8–21.8) | 321 (320–321) | 4967 (4962–4972) |
| MHA, flattened tokens (explicit) | 1.6 (1.6–1.6) | 4.2 (4.2–4.2) | 50.0 (50.0–50.0) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.5 (1.5–1.5) | 4.8 (4.8–4.8) | 55.5 (55.5–55.8) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.5 (1.5–1.5) | 4.4 (4.4–4.4) | 49.9 (49.9–50.2) | OOM | skip |
| MHLA, flattened tokens | 1.9 (1.9–1.9) | 1.9 (1.9–1.9) | 4.6 (4.6–4.6) | 17.4 (17.4–17.4) | 77.1 (76.9–77.2) |
| CLA (elu, bmm) | 1.8 (1.8–1.8) | 1.8 (1.8–1.8) | 4.6 (4.6–4.6) | 17.5 (17.5–17.5) | 67.7 (67.7–67.7) |
| CLA conv backend | 1.7 (1.7–1.7) | 1.8 (1.8–1.8) | 4.3 (4.3–4.3) | 14.9 (14.9–14.9) | 56.6 (56.6–56.6) |
| KVT top-100, flattened | 1.7 (1.7–1.7) | 7.5 (7.5–7.5) | 87.7 (87.7–87.7) | OOM | skip |
| ConvNN k=9, flattened | 2.0 (2.0–2.0) | 5.8 (5.8–5.8) | 48.7 (48.7–49.5) | OOM | skip |
| ConvNN sampled 32, flattened | 2.5 (2.5–2.5) | 3.1 (3.1–3.1) | 11.8 (11.8–11.8) | 43.2 (43.1–43.4) | 194 (194–194) |
| ConvNN fast k=9, flattened | 2.1 (2.1–2.1) | 5.1 (5.1–5.1) | 46.0 (45.9–46.1) | OOM | skip |
| CLA relu | 1.8 (1.8–1.8) | 1.8 (1.8–1.9) | 4.6 (4.6–4.6) | 17.3 (17.3–17.3) | 67.0 (67.0–67.0) |
| CLA softmax feature map | 2.0 (2.0–2.0) | 2.1 (2.1–2.1) | 5.2 (5.2–5.2) | 19.4 (19.4–19.5) | 75.4 (75.4–75.4) |
| CLA focused | 2.8 (2.8–2.8) | 2.8 (2.8–2.8) | 6.0 (6.0–6.0) | 22.9 (22.9–22.9) | 88.5 (88.5–88.5) |
| CLA qkv kernel 3 | 1.9 (1.9–1.9) | 2.3 (2.3–2.3) | 7.7 (7.7–7.7) | 29.3 (29.2–29.3) | 115 (115–115) |
| CLA kv_stride 2 | 1.8 (1.8–1.8) | 2.0 (2.0–2.0) | 3.9 (3.9–3.9) | 14.0 (13.9–14.0) | 53.6 (53.6–53.7) |
| CLA local 3 | 2.0 (2.0–2.0) | 2.0 (2.0–2.0) | 5.1 (5.1–5.1) | 19.0 (19.0–19.0) | 74.0 (74.0–74.0) |
| CLA blocks 4 | 2.7 (2.7–2.8) | 2.8 (2.8–2.8) | 4.0 (4.0–4.0) | 14.7 (14.7–14.7) | 56.5 (56.5–56.5) |
| CLA blocks 4 + local 3 | 3.2 (3.2–3.4) | 3.3 (3.3–3.4) | 4.5 (4.5–4.5) | 16.3 (16.3–16.3) | 62.7 (62.7–62.7) |
| CLA flattened to 1D | 2.1 (2.0–2.1) | 2.1 (2.1–2.1) | 4.7 (4.7–4.7) | 17.5 (17.5–17.5) | 68.0 (68.0–68.0) |

Peak GPU memory, 2D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=16,384 | N=65,536 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 966 | 3859 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 1032 | 4122 |
| CLA (elu, bmm) | 21 | 63 | 244 | 968 | 3866 |
| CLA conv backend | 21 | 63 | 244 | 968 | 3866 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | OOM | skip |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 3974 | 15891 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | OOM | skip |
| CLA relu | 20 | 51 | 196 | 776 | 3098 |
| CLA softmax feature map | 22 | 63 | 244 | 968 | 3866 |
| CLA focused | 28 | 83 | 327 | 1300 | 5194 |
| CLA qkv kernel 3 | 50 | 93 | 257 | 980 | 3878 |
| CLA kv_stride 2 | 21 | 54 | 198 | 778 | 3095 |
| CLA local 3 | 22 | 67 | 260 | 1032 | 4122 |
| CLA blocks 4 | 32 | 75 | 269 | 1044 | 4146 |
| CLA blocks 4 + local 3 | 32 | 75 | 269 | 1044 | 4146 |
| CLA flattened to 1D | 21 | 63 | 244 | 968 | 3866 |

#### 3D

| Layer | N=256 (8×8×4) | N=1,024 (16×8×8) | N=4,096 (16×16×16) | N=16,384 (32×32×16) | N=65,536 (64×32×32) |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 1.1 (1.1–1.1) | 2.1 (2.1–2.1) | 21.8 (21.8–21.8) | 321 (321–321) | 4970 (4965–4978) |
| MHA, flattened tokens (explicit) | 1.8 (1.8–1.8) | 4.2 (4.2–4.2) | 50.0 (50.0–50.0) | OOM | skip |
| ConvMHA, channel-first (SDPA) | 1.7 (1.7–1.8) | 5.1 (5.1–5.1) | 56.9 (56.9–57.1) | OOM | skip |
| ConvMHA, channel-first (explicit) | 1.7 (1.7–1.7) | 4.7 (4.7–4.7) | 51.3 (51.3–51.3) | OOM | skip |
| MHLA, flattened tokens | 2.1 (1.9–2.1) | 2.1 (2.1–2.2) | 4.6 (4.6–4.6) | 17.4 (17.4–17.4) | 76.7 (76.6–76.8) |
| CLA (elu, bmm) | 2.1 (2.0–2.1) | 2.1 (2.1–2.1) | 6.1 (6.1–6.1) | 20.5 (20.5–20.5) | 75.5 (75.5–75.6) |
| CLA conv backend | 1.8 (1.7–1.8) | 2.0 (2.0–2.0) | 5.9 (5.9–5.9) | 19.6 (19.5–19.6) | 67.0 (67.0–67.0) |
| KVT top-100, flattened | 1.7 (1.7–1.7) | 7.5 (7.5–7.5) | 87.7 (87.7–87.7) | OOM | skip |
| ConvNN k=9, flattened | 2.0 (2.0–2.0) | 5.8 (5.8–5.8) | 48.7 (48.7–49.5) | OOM | skip |
| ConvNN sampled 32, flattened | 2.8 (2.8–2.8) | 3.2 (3.2–3.2) | 11.8 (11.8–11.8) | 43.2 (43.1–43.4) | 194 (194–194) |
| ConvNN fast k=9, flattened | 2.3 (2.3–2.3) | 5.2 (5.2–5.2) | 46.0 (46.0–46.1) | OOM | skip |
| CLA relu | 2.0 (2.0–2.1) | 2.0 (2.0–2.0) | 6.1 (6.1–6.1) | 20.4 (20.4–20.4) | 74.8 (74.8–74.8) |
| CLA softmax feature map | 2.3 (2.3–2.3) | 2.1 (2.1–2.3) | 6.6 (6.6–6.6) | 22.5 (22.5–22.5) | 83.2 (83.2–83.2) |
| CLA focused | 2.9 (2.9–2.9) | 2.9 (2.9–2.9) | 7.4 (7.4–7.4) | 26.0 (26.0–26.0) | 96.3 (96.3–96.4) |
| CLA qkv kernel 3 | 4.6 (4.6–4.6) | 12.4 (12.4–12.4) | 41.7 (41.7–41.7) | 159 (159–159) | 632 (632–632) |
| CLA kv_stride 2 | 1.9 (1.8–1.9) | 1.9 (1.9–1.9) | 5.0 (5.0–5.0) | 15.7 (15.7–15.7) | 58.8 (58.8–58.9) |
| CLA local 3 | 2.2 (2.2–2.2) | 2.3 (2.2–2.3) | 6.9 (6.9–6.9) | 23.5 (23.5–23.5) | 86.5 (86.5–86.5) |
| CLA blocks 4 | 3.1 (3.1–3.1) | 3.1 (3.1–3.2) | 5.6 (5.6–5.6) | 17.7 (17.7–17.7) | 64.0 (64.0–64.1) |
| CLA blocks 4 + local 3 | 3.3 (3.3–3.4) | 3.4 (3.3–3.4) | 6.4 (6.4–6.4) | 20.7 (20.7–20.7) | 75.0 (75.0–75.0) |
| CLA flattened to 1D | 2.1 (2.0–2.1) | 2.1 (2.1–2.1) | 4.7 (4.7–4.7) | 17.5 (17.5–17.5) | 68.0 (68.0–68.0) |

Peak GPU memory, 3D (MiB):

| Layer | N=256 | N=1,024 | N=4,096 | N=16,384 | N=65,536 |
|---|---|---|---|---|---|
| MHA, flattened tokens (SDPA) | 21 | 62 | 243 | 966 | 3859 |
| MHA, flattened tokens (explicit) | 42 | 546 | 8322 | OOM | skip |
| ConvMHA, channel-first (SDPA) | 40 | 538 | 8290 | OOM | skip |
| ConvMHA, channel-first (explicit) | 40 | 538 | 8290 | OOM | skip |
| MHLA, flattened tokens | 25 | 71 | 260 | 1032 | 4122 |
| CLA (elu, bmm) | 21 | 63 | 244 | 968 | 3866 |
| CLA conv backend | 21 | 63 | 244 | 968 | 3866 |
| KVT top-100, flattened | 51 | 604 | 8934 | OOM | skip |
| ConvNN k=9, flattened | 60 | 306 | 4258 | OOM | skip |
| ConvNN sampled 32, flattened | 64 | 250 | 995 | 3974 | 15891 |
| ConvNN fast k=9, flattened | 49 | 298 | 4258 | OOM | skip |
| CLA relu | 20 | 51 | 196 | 776 | 3098 |
| CLA softmax feature map | 22 | 63 | 244 | 968 | 3866 |
| CLA focused | 28 | 83 | 327 | 1300 | 5194 |
| CLA qkv kernel 3 | 63 | 103 | 284 | 1008 | 3906 |
| CLA kv_stride 2 | 25 | 55 | 194 | 749 | 2970 |
| CLA local 3 | 23 | 67 | 260 | 1032 | 4122 |
| CLA blocks 4 | 57 | 100 | 294 | 1069 | 4171 |
| CLA blocks 4 + local 3 | 57 | 100 | 294 | 1069 | 4171 |
| CLA flattened to 1D | 21 | 63 | 244 | 968 | 3866 |

### cpu_fp32_dims

**AMD EPYC-Milan Processor, 32 threads**, PyTorch 2.15.0+cu132, fp32. forward + backward time in ms, C = 256, 8 heads, batch 4; median of 3 runs of 5 steps (min–max).

#### 1D

| Layer | N=256 (256) | N=1,024 (1024) | N=4,096 (4096) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 8.2 (8.2–17.1) | 43.4 (41.6–44.6) | 277 (272–311) |
| MHA, flattened tokens (explicit) | 9.1 (8.5–11.0) | 126 (121–136) | 1761 (1716–1814) |
| ConvMHA, channel-first (SDPA) | 7.6 (7.5–7.7) | 114 (111–126) | 1921 (1883–1957) |
| ConvMHA, channel-first (explicit) | 7.2 (7.1–8.1) | 135 (131–140) | 1704 (1701–1704) |
| MHLA, flattened tokens | 7.3 (7.2–7.4) | 19.3 (18.7–19.3) | 107 (104–127) |
| CLA (elu, bmm) | 8.5 (8.4–8.7) | 17.8 (17.5–19.1) | 93.6 (91.6–94.0) |
| CLA conv backend | 8.7 (8.6–9.2) | 20.1 (19.8–22.1) | 102 (94–124) |
| KVT top-100, flattened | 9.7 (9.6–9.8) | 285 (281–288) | 4056 (4013–4167) |
| ConvNN k=9, flattened | 12.3 (12.1–12.5) | 219 (211–225) | 1820 (1806–1837) |
| ConvNN sampled 32, flattened | 12.0 (12.0–12.1) | 92.0 (89.4–114.4) | 418 (414–426) |
| CLA relu | 7.8 (7.7–7.9) | 16.7 (16.6–16.9) | 100 (100–104) |
| CLA softmax feature map | 8.5 (8.5–8.7) | 16.9 (16.7–17.2) | 101 (101–107) |
| CLA focused | 15.0 (15.0–15.2) | 45.1 (45.1–45.4) | 185 (183–187) |
| CLA qkv kernel 3 | 8.8 (8.7–8.9) | 22.0 (21.9–22.5) | 116 (114–132) |
| CLA kv_stride 2 | 7.8 (7.8–9.7) | 15.1 (15.1–15.4) | 76.6 (75.7–76.7) |
| CLA local 3 | 9.1 (8.9–9.1) | 19.0 (18.9–19.0) | 116 (114–143) |
| CLA blocks 4 | 9.0 (8.9–11.0) | 17.4 (17.3–18.8) | 89.4 (89.4–89.5) |
| CLA blocks 4 + local 3 | 9.9 (9.9–10.1) | 19.1 (18.9–19.3) | 109 (109–125) |
| CLA causal (1D, chunked) | 10.6 (10.5–12.4) | 21.9 (21.8–23.9) | 133 (131–133) |

#### 2D

| Layer | N=256 (16×16) | N=1,024 (32×32) | N=4,096 (64×64) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 5.4 (5.3–5.4) | 26.2 (25.7–28.9) | 247 (242–257) |
| MHA, flattened tokens (explicit) | 5.6 (5.6–5.7) | 137 (121–139) | 1771 (1751–1788) |
| ConvMHA, channel-first (SDPA) | 7.7 (7.6–8.0) | 129 (123–130) | 1927 (1894–1943) |
| ConvMHA, channel-first (explicit) | 7.7 (7.5–7.8) | 128 (122–130) | 1701 (1666–1723) |
| MHLA, flattened tokens | 7.1 (6.9–7.1) | 19.3 (19.1–20.0) | 115 (109–126) |
| CLA (elu, bmm) | 8.6 (8.5–18.2) | 18.7 (18.3–19.0) | 91.4 (89.5–91.5) |
| CLA conv backend | 8.2 (8.2–8.4) | 19.5 (19.3–19.7) | 91.8 (88.8–97.8) |
| KVT top-100, flattened | 9.4 (9.3–9.5) | 283 (279–289) | 3900 (3831–3976) |
| ConvNN k=9, flattened | 11.3 (11.1–11.6) | 176 (170–213) | 1803 (1780–1813) |
| ConvNN sampled 32, flattened | 11.9 (11.6–13.6) | 81.0 (79.8–82.4) | 435 (432–450) |
| CLA relu | 7.6 (7.4–7.6) | 16.3 (16.3–16.5) | 93.4 (92.6–103.9) |
| CLA softmax feature map | 8.4 (8.3–8.5) | 20.9 (19.3–23.1) | 76.9 (75.4–79.1) |
| CLA focused | 14.3 (14.2–14.3) | 47.3 (45.6–49.1) | 201 (196–210) |
| CLA qkv kernel 3 | 12.5 (12.5–12.5) | 33.0 (32.3–33.7) | 147 (147–165) |
| CLA kv_stride 2 | 7.9 (7.7–7.9) | 13.7 (13.5–13.8) | 70.1 (70.0–71.3) |
| CLA local 3 | 8.5 (8.4–8.5) | 17.8 (17.7–17.9) | 98.7 (95.2–109.7) |
| CLA blocks 4 | 11.6 (11.4–11.8) | 19.6 (19.1–21.4) | 83.9 (83.0–84.2) |
| CLA blocks 4 + local 3 | 12.5 (12.3–12.5) | 21.6 (21.3–21.7) | 118 (111–119) |
| CLA flattened to 1D | 7.5 (7.5–7.5) | 17.9 (17.3–18.0) | 87.5 (86.1–90.3) |

#### 3D

| Layer | N=256 (8×8×4) | N=1,024 (16×8×8) | N=4,096 (16×16×16) |
|---|---|---|---|
| MHA, flattened tokens (SDPA) | 5.5 (5.4–5.5) | 25.8 (25.5–26.8) | 252 (250–256) |
| MHA, flattened tokens (explicit) | 5.9 (5.8–5.9) | 123 (122–124) | 1757 (1756–1797) |
| ConvMHA, channel-first (SDPA) | 7.5 (7.4–7.6) | 126 (126–146) | 1876 (1842–1917) |
| ConvMHA, channel-first (explicit) | 7.4 (7.3–17.3) | 119 (119–131) | 1746 (1698–1770) |
| MHLA, flattened tokens | 7.1 (7.1–7.4) | 18.1 (17.9–18.2) | 90.7 (85.5–117.4) |
| CLA (elu, bmm) | 7.9 (7.8–7.9) | 16.4 (16.3–16.8) | 90.0 (89.3–92.1) |
| CLA conv backend | 8.5 (8.4–8.6) | 16.9 (16.6–16.9) | 102 (101–115) |
| KVT top-100, flattened | 9.2 (9.1–9.3) | 305 (298–307) | 4004 (3861–4024) |
| ConvNN k=9, flattened | 11.5 (11.3–11.7) | 173 (169–180) | 1760 (1757–1785) |
| ConvNN sampled 32, flattened | 11.2 (11.2–11.7) | 82.2 (71.8–91.7) | 427 (424–428) |
| CLA relu | 7.3 (7.1–7.4) | 15.3 (15.0–15.5) | 88.1 (83.0–103.2) |
| CLA softmax feature map | 8.9 (8.5–10.4) | 17.6 (17.6–17.7) | 97.7 (96.4–98.1) |
| CLA focused | 14.7 (14.5–14.8) | 49.5 (47.7–52.3) | 209 (208–223) |
| CLA qkv kernel 3 | 73.9 (73.9–74.2) | 189 (187–190) | 1141 (1120–1161) |
| CLA kv_stride 2 | 8.9 (8.9–9.0) | 17.5 (16.6–17.6) | 75.6 (68.0–78.8) |
| CLA local 3 | 15.3 (15.2–16.9) | 33.3 (33.3–35.2) | 120 (119–121) |
| CLA blocks 4 | 22.8 (22.2–23.5) | 30.8 (30.7–31.0) | 97.0 (92.3–102.2) |
| CLA blocks 4 + local 3 | 29.5 (29.1–30.2) | 45.4 (45.4–46.0) | 131 (131–151) |
| CLA flattened to 1D | 8.1 (7.9–10.0) | 16.8 (16.3–17.2) | 88.4 (87.7–92.2) |

