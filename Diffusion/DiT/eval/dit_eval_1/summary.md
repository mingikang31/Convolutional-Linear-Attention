| run | model | attention | FID | sFID | IS | Prec | Recall | params (M) | loss | steps/s | train h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 07_dit_b2_kvt_3000ep_ema_cfg1.5 | DiT-B/2 | kvt topk=64 | 33.87 | 47.59 | 13.58 | 0.418 | 0.311 | 129.7 | 0.1278 | 1.68 | 72.85 |
| 05_fcdit_b2_mha_3000ep_ema_cfg1.5 | FCDiT-B/2 | mha | 36.04 | 50.71 | 13.57 | 0.408 | 0.298 | 129.8 | 0.1250 | 1.98 | 61.53 |
| 01_dit_b2_mha_3000ep_ema_cfg1.5 | DiT-B/2 | mha | 36.27 | 50.32 | 13.30 | 0.402 | 0.289 | 129.8 | 0.1247 | 2.04 | 59.88 |
| 08_dit_b2_convnn_3000ep_ema_cfg1.5 | DiT-B/2 | convnn convnn_k=9 convnn_type=depthwise | 40.32 | 46.41 | 13.94 | 0.379 | 0.336 | 129.7 | 0.1329 | 1.39 | 88.08 |
| 19_dit_b2_cla_dynkernel3_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=1 kv_stride_type=depthwise dynamic_kernel_size=3 init=fused | 44.37 | 55.89 | 13.70 | 0.349 | 0.257 | 129.8 | 0.1167 | 1.68 | 72.61 |
| 06_fcdit_b2_cla_blk_loc_3000ep_ema_cfg1.5 | FCDiT-B/2 | cla feature_map=elu backend=einsum num_blocks=2 local_kernel_size=3 qkv_kernel_size=1 | 44.88 | 55.74 | 13.77 | 0.359 | 0.285 | 129.8 | 0.1193 | 1.78 | 55.76 |
| 18_dit_b2_cla_dynkernel2_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=1 kv_stride_type=depthwise dynamic_kernel_size=2 init=fused | 51.32 | 57.22 | 13.84 | 0.305 | 0.237 | 129.8 | 0.1222 | 1.81 | 67.34 |
| 02_dit_b2_mhla_3000ep_ema_cfg1.5 | DiT-B/2 | mhla feature_map=elu | 91.85 | 67.31 | 13.62 | 0.169 | 0.217 | 129.8 | 0.1254 | 2.00 | 60.95 |
| 04_fcdit_b2_cla_3000ep_ema_cfg1.5 | FCDiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 | 97.21 | 70.18 | 13.46 | 0.157 | 0.216 | 129.8 | 0.1241 | 1.94 | 62.91 |
| 03_dit_b2_cla_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 | 97.50 | 69.14 | 13.49 | 0.157 | 0.234 | 129.8 | 0.1251 | 1.95 | 62.63 |
