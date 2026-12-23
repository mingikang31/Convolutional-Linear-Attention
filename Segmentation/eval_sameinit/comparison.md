# SegFormer-B1 before and after the init / LayerNorm fixes

| dataset | config | old mIoU | new mIoU | change | old train loss | new train loss |
|---|---|---|---|---|---|---|
| cub | segformer_b1_cla | 90.12 | 91.05 | +0.94 | 0.071 | 0.064 |
| cub | segformer_b1_mha | 74.76 | 90.53 | +15.77 | 0.249 | 0.072 |
| cub | segformer_b1_mhla | 90.98 | 90.97 | -0.01 | 0.064 | 0.063 |
| pets | segformer_b1_cla | 91.75 | 93.39 | +1.64 | 0.093 | 0.063 |
| pets | segformer_b1_mha | 79.58 | 93.43 | +13.85 | 0.257 | 0.065 |
| pets | segformer_b1_mhla | 93.94 | 93.80 | -0.14 | 0.056 | 0.054 |
| voc | segformer_b1_cla | 17.25 | 24.87 | +7.62 | 0.579 | 0.366 |
| voc | segformer_b1_mha | 4.73 | 24.01 | +19.28 | 1.377 | 0.444 |
| voc | segformer_b1_mhla | 22.82 | 22.99 | +0.17 | 0.378 | 0.391 |
