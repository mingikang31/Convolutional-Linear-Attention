# Segmentation experiments

Test split at each image's original resolution (VOC: val). fg IoU: foreground IoU (CUB, Pets). ms/img: inference, batch 1. train h: training time without validation. peak GiB: training memory.

## 04_segformer: SegFormer B0 / B1 / B2 with interchangeable attention

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_mha | segformer-b0 | mha | 0.8984 | 0.8248 | 0.9753 | 0.8948 | 0.8948 (50) | 3.7 | 7.8 | 0.20 | 1.0 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.8924 | 0.8147 | 0.9736 | 0.8879 | 0.8879 (50) | 3.2 | 8.7 | 0.22 | 1.2 |
| segformer_b0_cla | segformer-b0 | cla | 0.8944 | 0.8180 | 0.9741 | 0.8922 | 0.8922 (50) | 3.2 | 9.4 | 0.23 | 1.2 |
| segformer_b1_mha | segformer-b1 | mha | 0.9053 | 0.8367 | 0.9770 | 0.9002 | 0.9009 (45) | 13.7 | 7.9 | 0.21 | 1.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9097 | 0.8441 | 0.9782 | 0.9063 | 0.9063 (50) | 11.8 | 8.6 | 0.22 | 1.8 |
| segformer_b1_cla | segformer-b1 | cla | 0.9105 | 0.8456 | 0.9784 | 0.9067 | 0.9067 (50) | 11.8 | 9.3 | 0.23 | 1.8 |
| segformer_b2_mha | segformer-b2 | mha | 0.9059 | 0.8377 | 0.9772 | 0.9014 | 0.9014 (50) | 24.7 | 14.2 | 0.34 | 2.3 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9148 | 0.8529 | 0.9795 | 0.9149 | 0.9149 (50) | 20.4 | 16.1 | 0.37 | 2.8 |
| segformer_b2_cla | segformer-b2 | cla | 0.9163 | 0.8554 | 0.9799 | 0.9115 | 0.9115 (50) | 20.4 | 16.9 | 0.39 | 2.9 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.8967 | 0.8220 | 0.9747 | 0.8943 | 0.8943 (50) | 3.2 | 8.2 | 0.41 | 6.2 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.8984 | 0.8249 | 0.9752 | 0.8956 | 0.8956 (50) | 3.2 | 8.7 | 0.47 | 1.5 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_mha | segformer-b0 | mha | 0.9246 | 0.9023 | 0.9644 | 0.9286 | 0.9304 (75) | 3.7 | 7.8 | 0.20 | 1.0 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.9179 | 0.8939 | 0.9610 | 0.9253 | 0.9271 (75) | 3.2 | 8.9 | 0.22 | 1.2 |
| segformer_b0_cla | segformer-b0 | cla | 0.9205 | 0.8971 | 0.9623 | 0.9275 | 0.9294 (75) | 3.2 | 9.6 | 0.23 | 1.2 |
| segformer_b1_mha | segformer-b1 | mha | 0.9343 | 0.9146 | 0.9692 | 0.9407 | 0.9407 (80) | 13.7 | 8.0 | 0.21 | 1.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9380 | 0.9193 | 0.9710 | 0.9472 | 0.9472 (80) | 11.8 | 8.8 | 0.22 | 1.8 |
| segformer_b1_cla | segformer-b1 | cla | 0.9339 | 0.9142 | 0.9690 | 0.9424 | 0.9424 (80) | 11.8 | 9.4 | 0.23 | 1.8 |
| segformer_b2_mha | segformer-b2 | mha | 0.9367 | 0.9176 | 0.9703 | 0.9479 | 0.9479 (80) | 24.7 | 13.8 | 0.34 | 2.3 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9406 | 0.9227 | 0.9723 | 0.9411 | 0.9419 (75) | 20.4 | 16.2 | 0.36 | 2.8 |
| segformer_b2_cla | segformer-b2 | cla | 0.9413 | 0.9235 | 0.9726 | 0.9419 | 0.9447 (75) | 20.4 | 17.0 | 0.38 | 2.9 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.9236 | 0.9011 | 0.9639 | 0.9276 | 0.9276 (80) | 3.2 | 8.4 | 0.40 | 6.2 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.9213 | 0.8980 | 0.9628 | 0.9339 | 0.9339 (80) | 3.2 | 8.7 | 0.45 | 1.5 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_mha | segformer-b0 | mha | 0.2117 | - | 0.7608 | 0.1864 | 0.1898 (90) | 3.7 | 7.6 | 0.11 | 1.1 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.2202 | - | 0.7693 | 0.1984 | 0.1984 (100) | 3.3 | 9.0 | 0.12 | 1.3 |
| segformer_b0_cla | segformer-b0 | cla | 0.2150 | - | 0.7642 | 0.1902 | 0.1902 (100) | 3.3 | 9.4 | 0.12 | 1.3 |
| segformer_b1_mha | segformer-b1 | mha | 0.2401 | - | 0.7750 | 0.2055 | 0.2139 (75) | 13.7 | 8.2 | 0.11 | 1.7 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.2299 | - | 0.7671 | 0.2280 | 0.2280 (100) | 11.8 | 8.8 | 0.11 | 2.0 |
| segformer_b1_cla | segformer-b1 | cla | 0.2487 | - | 0.7754 | 0.2518 | 0.2518 (100) | 11.8 | 9.7 | 0.12 | 2.0 |
| segformer_b2_mha | segformer-b2 | mha | 0.2436 | - | 0.7738 | 0.2148 | 0.2196 (80) | 24.7 | 14.4 | 0.17 | 2.5 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.2545 | - | 0.7814 | 0.2840 | 0.2935 (95) | 20.4 | 16.3 | 0.19 | 3.0 |
| segformer_b2_cla | segformer-b2 | cla | 0.2590 | - | 0.7813 | 0.2622 | 0.2622 (100) | 20.4 | 17.1 | 0.20 | 3.0 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.2036 | - | 0.7579 | 0.1771 | 0.1807 (80) | 3.3 | 8.7 | 0.21 | 6.3 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.2102 | - | 0.7593 | 0.1707 | 0.1773 (90) | 3.2 | 9.0 | 0.27 | 1.6 |

## segformer_b1_sameinit: SegFormer-B1, same attention init and LayerNorm after the mha K/V reduction

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_mha | segformer-b1 | mha | 0.9053 | 0.8367 | 0.9770 | 0.9002 | 0.9009 (45) | 13.7 | 7.9 | 0.21 | 1.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9097 | 0.8441 | 0.9782 | 0.9063 | 0.9063 (50) | 11.8 | 8.6 | 0.22 | 1.8 |
| segformer_b1_cla | segformer-b1 | cla | 0.9105 | 0.8456 | 0.9784 | 0.9067 | 0.9067 (50) | 11.8 | 9.3 | 0.23 | 1.8 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_mha | segformer-b1 | mha | 0.9343 | 0.9146 | 0.9692 | 0.9407 | 0.9407 (80) | 13.7 | 8.0 | 0.21 | 1.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9380 | 0.9193 | 0.9710 | 0.9472 | 0.9472 (80) | 11.8 | 8.8 | 0.22 | 1.8 |
| segformer_b1_cla | segformer-b1 | cla | 0.9339 | 0.9142 | 0.9690 | 0.9424 | 0.9424 (80) | 11.8 | 9.4 | 0.23 | 1.8 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_mha | segformer-b1 | mha | 0.2401 | - | 0.7750 | 0.2055 | 0.2139 (75) | 13.7 | 8.2 | 0.11 | 1.7 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.2299 | - | 0.7671 | 0.2280 | 0.2280 (100) | 11.8 | 8.8 | 0.11 | 2.0 |
| segformer_b1_cla | segformer-b1 | cla | 0.2487 | - | 0.7754 | 0.2518 | 0.2518 (100) | 11.8 | 9.7 | 0.12 | 2.0 |
