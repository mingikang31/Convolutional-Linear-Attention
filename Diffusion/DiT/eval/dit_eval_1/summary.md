| run | model | attention | FID | sFID | IS | Prec | Recall | params (M) | loss | steps/s | train h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 01_dit_b2_mha_3000ep_ema_cfg1.5 | DiT-B/2 | mha | 36.27 | 50.32 | 13.30 | 0.402 | 0.289 | 129.8 | 0.1247 | 2.04 | 59.88 |
| 02_dit_b2_mhla_3000ep_ema_cfg1.5 | DiT-B/2 | mhla feature_map=elu | 91.85 | 67.31 | 13.62 | 0.169 | 0.217 | 129.8 | 0.1254 | 2.00 | 60.95 |
| 03_dit_b2_cla_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 | 97.50 | 69.14 | 13.49 | 0.157 | 0.234 | 129.8 | 0.1251 | 1.95 | 62.63 |
| 04_fcdit_b2_cla_3000ep_ema_cfg1.5 | FCDiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 | 97.21 | 70.18 | 13.46 | 0.157 | 0.216 | 129.8 | 0.1241 | 1.94 | 62.91 |
| 05_fcdit_b2_mha_3000ep_ema_cfg1.5 | FCDiT-B/2 | mha | 36.04 | 50.71 | 13.57 | 0.408 | 0.298 | 129.8 | 0.1250 | 1.98 | 61.53 |
| 06_fcdit_b2_cla_blk_loc_3000ep_ema_cfg1.5 | FCDiT-B/2 | cla feature_map=elu backend=einsum num_blocks=2 local_kernel_size=3 qkv_kernel_size=1 | 44.88 | 55.74 | 13.77 | 0.359 | 0.285 | 129.8 | 0.1193 | 1.78 | 55.76 |
| 07_dit_b2_kvt_3000ep_ema_cfg1.5 | DiT-B/2 | kvt topk=64 | 33.87 | 47.59 | 13.58 | 0.418 | 0.311 | 129.7 | 0.1278 | 1.68 | 72.85 |
| 08_dit_b2_convnn_3000ep_ema_cfg1.5 | DiT-B/2 | convnn convnn_k=9 convnn_type=depthwise | 40.32 | 46.41 | 13.94 | 0.379 | 0.336 | 129.7 | 0.1329 | 1.39 | 88.08 |
| 11_dit_b2_cla_sameinit_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 init=fused | 92.80 | 68.01 | 13.46 | 0.166 | 0.223 | 129.8 | 0.1255 | 1.94 | 62.94 |
| 12_dit_b2_cla_relu_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=relu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=1 kv_stride_type=depthwise dynamic_kernel_size=1 init=fused | 183.69 | 81.27 | 9.83 | 0.047 | 0.277 | 129.8 | 0.1749 | 2.03 | 60.15 |
| 13_dit_b2_cla_softmax_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=softmax backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=1 kv_stride_type=depthwise dynamic_kernel_size=1 init=fused | 79.73 | 63.50 | 13.99 | 0.201 | 0.209 | 129.8 | 0.1273 | 1.95 | 62.69 |
| 15_dit_b2_cla_performer_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=performer backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=1 kv_stride_type=depthwise dynamic_kernel_size=1 init=fused | 112.04 | 73.11 | 13.00 | 0.132 | 0.269 | 129.8 | 0.1275 | 1.88 | 65.12 |
| 16_dit_b2_cla_kvstride2_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=2 kv_stride_type=depthwise dynamic_kernel_size=1 init=fused | 77.31 | 63.98 | 13.78 | 0.207 | 0.231 | 129.8 | 0.1254 | 2.08 | 58.86 |
| 17_dit_b2_cla_kvstride4_3000ep_ema_cfg1.5 | DiT-B/2 | cla feature_map=elu backend=einsum num_blocks=None local_kernel_size=0 qkv_kernel_size=1 kv_stride=4 kv_stride_type=depthwise dynamic_kernel_size=1 init=fused | 117.15 | 76.95 | 13.07 | 0.121 | 0.229 | 129.9 | 0.1221 | 2.09 | 58.55 |
