# Segmentation results

240 evaluated runs, generated 2026-12-22 16:44. Test split at each image's original resolution (VOC: val). mIoU over all classes, background included; fg IoU = foreground class (CUB, Pets). Best value per column in **bold**.

## Experiment scripts

- `01_baselines`: Classic models without attention, and SegFormer-B1
- `02_conv_replace`: Convolutions replaced by attention (--attn-mode replace)
- `03_attention_insert`: Attention added after the convolutions (--attn-mode insert)
- `04_segformer`: SegFormer B0 / B1 / B2 with interchangeable attention
- `05_cla_ablations`: CLA ablations (SegFormer-B1 and U-Net with CLA stages)
- `06_resolution`: 512 px training (batch 8)

## 1. Best configuration per dataset

| dataset | config | model | attention | mIoU | fg IoU | params (M) |
|---|---|---|---|---|---|---|
| CUB-200-2011 | deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9521 | 0.9168 | 26.4 |
| Oxford-IIIT Pet | pspnet_rep_mha | pspnet | rep-mha | 0.9802 | 0.9740 | 28.8 |
| Pascal VOC 2012 (val) | deeplabv3plus | deeplabv3plus | none | 0.7612 | - | 40.4 |

## 2. All configurations across datasets

Ranked by the mean mIoU over the datasets a configuration has run on (n = how many).

| config | model | attention | cub | pets | voc | mean | n | params (M) |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | deeplabv3plus | none | 0.9517 | 0.9789 | **0.7612** | **0.8973** | 3 | 40.4 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9521 | 0.9788 | 0.7549 | 0.8953 | 3 | 26.4 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9516 | 0.9783 | 0.7542 | 0.8947 | 3 | 26.4 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | **0.9521** | 0.9792 | 0.7524 | 0.8946 | 3 | 26.4 |
| pspnet_mha | pspnet | mha | 0.9482 | 0.9792 | 0.7548 | 0.8941 | 3 | 49.8 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9517 | 0.9773 | 0.7532 | 0.8941 | 3 | 41.2 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9473 | **0.9802** | 0.7521 | 0.8932 | 3 | 28.8 |
| pspnet_cla | pspnet | cla | 0.9480 | 0.9793 | 0.7499 | 0.8924 | 3 | 49.8 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9470 | 0.9785 | 0.7515 | 0.8923 | 3 | 28.8 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9516 | 0.9780 | 0.7472 | 0.8923 | 3 | 41.2 |
| pspnet | pspnet | none | 0.9475 | 0.9790 | 0.7355 | 0.8873 | 3 | 46.6 |
| fcn8s | fcn8s | none | 0.9428 | 0.9771 | 0.7063 | 0.8754 | 3 | 33.0 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9518 | 0.9782 | 0.6915 | 0.8739 | 3 | 25.9 |
| pspnet_rep_none | pspnet | rep-none | 0.9468 | 0.9776 | 0.6767 | 0.8671 | 3 | 26.7 |
| segnet | segnet | none | 0.9514 | 0.9745 | 0.6342 | 0.8534 | 3 | 29.5 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9282 | 0.9449 | 0.2815 | 0.7182 | 3 | 11.8 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9163 | 0.9442 | 0.2368 | 0.6991 | 3 | 20.4 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9335 | 0.9552 | 0.2048 | 0.6978 | 3 | 47.6 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9335 | 0.9532 | 0.1984 | 0.6950 | 3 | 47.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9098 | 0.9394 | 0.2282 | 0.6925 | 3 | 11.8 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9288 | 0.9491 | 0.1843 | 0.6874 | 3 | 47.6 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9236 | 0.9365 | 0.2008 | 0.6869 | 3 | 11.8 |
| unet_mhla | unet | mhla | 0.9340 | 0.9532 | 0.1730 | 0.6867 | 3 | 43.7 |
| unet_cla | unet | cla | 0.9343 | 0.9521 | 0.1564 | 0.6809 | 3 | 43.7 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9293 | 0.9471 | 0.1638 | 0.6801 | 3 | 32.7 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.8987 | 0.9236 | 0.2155 | 0.6793 | 3 | 11.8 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.8972 | 0.9184 | 0.2216 | 0.6791 | 3 | 11.8 |
| segformer_b2_cla | segformer-b2 | cla | 0.9107 | 0.9281 | 0.1912 | 0.6767 | 3 | 20.4 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.8927 | 0.9206 | 0.2165 | 0.6766 | 3 | 3.3 |
| unet | unet | none | 0.9265 | 0.9426 | 0.1543 | 0.6745 | 3 | 31.0 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9252 | 0.9463 | 0.1502 | 0.6739 | 3 | 32.7 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.8989 | 0.9256 | 0.1967 | 0.6737 | 3 | 3.3 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9261 | 0.9448 | 0.1478 | 0.6729 | 3 | 34.2 |
| unet_kvt | unet | kvt-top64 | 0.9283 | 0.9434 | 0.1426 | 0.6714 | 3 | 43.7 |
| unet_rep_none_lv1 | unet | rep-none | 0.9142 | 0.9306 | 0.1694 | 0.6714 | 3 | 25.8 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.8986 | 0.9202 | 0.1927 | 0.6705 | 3 | 3.2 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9045 | 0.9320 | 0.1746 | 0.6704 | 3 | 20.0 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9260 | 0.9457 | 0.1365 | 0.6694 | 3 | 34.2 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9262 | 0.9419 | 0.1336 | 0.6673 | 3 | 43.7 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9251 | 0.9433 | 0.1334 | 0.6673 | 3 | 43.7 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9045 | 0.9162 | 0.1810 | 0.6672 | 3 | 11.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9051 | 0.9214 | 0.1731 | 0.6665 | 3 | 11.8 |
| unet_mha | unet | mha | 0.9278 | 0.9459 | 0.1235 | 0.6657 | 3 | 43.7 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9281 | 0.9409 | 0.1279 | 0.6657 | 3 | 43.7 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9018 | 0.9176 | 0.1745 | 0.6646 | 3 | 11.8 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9023 | 0.9235 | 0.1660 | 0.6639 | 3 | 16.4 |
| segformer_b1_cla | segformer-b1 | cla | 0.9012 | 0.9175 | 0.1725 | 0.6637 | 3 | 11.8 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.8985 | 0.9054 | 0.1788 | 0.6609 | 3 | 11.8 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.8995 | 0.9021 | 0.1796 | 0.6604 | 3 | 11.8 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9067 | 0.9292 | 0.1441 | 0.6600 | 3 | 32.7 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9001 | 0.9140 | 0.1608 | 0.6583 | 3 | 11.8 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.8994 | 0.9378 | 0.1353 | 0.6575 | 3 | 32.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9070 | 0.9301 | 0.1344 | 0.6572 | 3 | 32.7 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9062 | 0.9304 | 0.1330 | 0.6566 | 3 | 32.7 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9088 | 0.9379 | 0.1224 | 0.6564 | 3 | 32.7 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9066 | 0.9358 | 0.1261 | 0.6562 | 3 | 32.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.8830 | 0.9101 | 0.1740 | 0.6557 | 3 | 32.3 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9050 | 0.9326 | 0.1291 | 0.6555 | 3 | 32.7 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.8982 | 0.9081 | 0.1591 | 0.6551 | 3 | 32.3 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9138 | 0.9334 | 0.1172 | 0.6548 | 3 | 34.2 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9047 | 0.9305 | 0.1274 | 0.6542 | 3 | 32.7 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.8852 | 0.9035 | 0.1672 | 0.6520 | 3 | 32.3 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9158 | 0.9348 | 0.1020 | 0.6508 | 3 | 34.2 |
| segformer_b0_cla | segformer-b0 | cla | 0.8835 | 0.8991 | 0.1575 | 0.6467 | 3 | 3.3 |
| unet_512 | unet | none | 0.9052 | 0.9237 | 0.1110 | 0.6466 | 3 | 31.0 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.8954 | 0.9156 | 0.1053 | 0.6388 | 3 | 34.2 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.8843 | 0.9099 | 0.1083 | 0.6342 | 3 | 32.3 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.8885 | 0.9109 | 0.1020 | 0.6338 | 3 | 32.6 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8666 | 0.8943 | 0.1336 | 0.6315 | 3 | 20.0 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.8579 | 0.9093 | 0.0947 | 0.6206 | 3 | 34.2 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8558 | 0.8809 | 0.1244 | 0.6204 | 3 | 32.3 |
| segformer_b0_mha | segformer-b0 | mha | 0.8547 | 0.8354 | 0.1036 | 0.5979 | 3 | 4.1 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.7933 | 0.8313 | 0.0767 | 0.5671 | 3 | 18.6 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7636 | 0.7884 | 0.1006 | 0.5508 | 3 | 32.2 |
| segformer_b2_mha | segformer-b2 | mha | 0.7517 | 0.8212 | 0.0528 | 0.5419 | 3 | 27.6 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7644 | 0.7582 | 0.0920 | 0.5382 | 3 | 32.2 |
| segformer_b1_mha | segformer-b1 | mha | 0.7476 | 0.7958 | 0.0473 | 0.5303 | 3 | 15.1 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7372 | 0.7166 | 0.0851 | 0.5130 | 3 | 32.2 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.7642 | 0.6326 | 0.0372 | 0.4780 | 3 | 15.1 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6384 | 0.6818 | 0.0403 | 0.4535 | 3 | 18.2 |

## 3. Leaderboard per dataset

val = validation mIoU (held-out 10% of the training split) of the evaluated checkpoint; best val = best during training (epoch). ms/img: inference at batch 1. train h: training time without validation.

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | mDice | pix acc | val | best val (ep) | params (M) | ms/img | train h | peak GiB | px | epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9521 | 0.9168 | 0.9751 | 0.9889 | 0.9520 | 0.9520 (50) | 26.4 | 8.3 | 0.22 | 2.0 | 256 | 50 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | **0.9521** | **0.9168** | **0.9751** | 0.9889 | 0.9521 | 0.9521 (50) | 26.4 | 7.8 | 0.20 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9518 | 0.9164 | 0.9750 | 0.9888 | 0.9509 | 0.9519 (45) | 25.9 | 7.0 | 0.18 | 1.8 | 256 | 50 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9517 | 0.9161 | 0.9749 | 0.9889 | 0.9525 | 0.9525 (50) | 41.1 | 8.2 | 0.22 | 2.1 | 256 | 50 |
| deeplabv3plus | deeplabv3plus | none | 0.9517 | 0.9161 | 0.9749 | 0.9888 | 0.9511 | 0.9511 (50) | 40.3 | 7.7 | 0.21 | 2.1 | 256 | 50 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9516 | 0.9160 | 0.9749 | 0.9888 | 0.9518 | 0.9518 (50) | 26.4 | 8.5 | 0.21 | 1.9 | 256 | 50 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9516 | 0.9159 | 0.9749 | **0.9889** | 0.9527 | 0.9530 (45) | 41.1 | 8.1 | 0.22 | 2.1 | 256 | 50 |
| segnet | segnet | none | 0.9514 | 0.9157 | 0.9748 | 0.9887 | 0.9492 | 0.9492 (50) | 29.4 | **3.7** | 0.31 | 3.6 | 256 | 50 |
| pspnet_mha | pspnet | mha | 0.9482 | 0.9101 | 0.9730 | 0.9880 | 0.9492 | 0.9492 (50) | 49.8 | 8.3 | 0.46 | 3.5 | 256 | 50 |
| pspnet_cla | pspnet | cla | 0.9480 | 0.9097 | 0.9729 | 0.9879 | 0.9484 | 0.9484 (50) | 49.8 | 8.3 | 0.46 | 3.5 | 256 | 50 |
| pspnet | pspnet | none | 0.9475 | 0.9089 | 0.9726 | 0.9878 | 0.9476 | 0.9476 (50) | 46.6 | 7.7 | 0.42 | 3.5 | 256 | 50 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9473 | 0.9086 | 0.9726 | 0.9878 | 0.9478 | 0.9478 (50) | 28.8 | 7.5 | 0.26 | 3.0 | 256 | 50 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9470 | 0.9079 | 0.9723 | 0.9877 | 0.9476 | 0.9476 (50) | 28.8 | 7.9 | 0.27 | 3.3 | 256 | 50 |
| pspnet_rep_none | pspnet | rep-none | 0.9468 | 0.9077 | 0.9723 | 0.9876 | 0.9473 | 0.9475 (45) | 26.7 | 6.5 | 0.22 | 2.7 | 256 | 50 |
| fcn8s | fcn8s | none | 0.9428 | 0.9007 | 0.9701 | 0.9866 | 0.9432 | 0.9432 (50) | 33.0 | 6.3 | 0.17 | 1.5 | 256 | 50 |
| unet_cla | unet | cla | 0.9343 | 0.8863 | 0.9654 | 0.9845 | 0.9314 | 0.9314 (50) | 43.7 | 4.7 | 0.38 | 4.8 | 256 | 50 |
| unet_mhla | unet | mhla | 0.9340 | 0.8857 | 0.9652 | 0.9844 | 0.9311 | 0.9324 (45) | 43.7 | 4.7 | 0.38 | 4.8 | 256 | 50 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9335 | 0.8849 | 0.9650 | 0.9843 | 0.9306 | 0.9306 (50) | 47.6 | 7.2 | 0.48 | 6.3 | 256 | 50 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9335 | 0.8848 | 0.9649 | 0.9843 | 0.9309 | 0.9309 (50) | 47.6 | 7.4 | 0.48 | 6.4 | 256 | 50 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9293 | 0.8777 | 0.9626 | 0.9833 | 0.9222 | 0.9228 (45) | 32.7 | 9.5 | 0.48 | 6.5 | 256 | 50 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9288 | 0.8769 | 0.9623 | 0.9831 | 0.9180 | 0.9180 (50) | 47.6 | 6.8 | 0.49 | 5.9 | 256 | 50 |
| unet_kvt | unet | kvt-top64 | 0.9283 | 0.8760 | 0.9621 | 0.9830 | 0.9221 | 0.9221 (50) | 43.7 | 4.8 | 0.39 | 4.8 | 256 | 50 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9282 | 0.8758 | 0.9620 | 0.9829 | 0.9260 | 0.9260 (50) | 11.8 | 9.1 | 0.56 | 3.4 | 512 | 50 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9281 | 0.8756 | 0.9619 | 0.9829 | 0.9226 | 0.9226 (50) | 43.7 | 4.9 | 0.44 | 4.7 | 256 | 50 |
| unet_mha | unet | mha | 0.9278 | 0.8751 | 0.9618 | 0.9828 | 0.9176 | 0.9176 (50) | 43.7 | 4.4 | 0.38 | 4.7 | 256 | 50 |
| unet | unet | none | 0.9265 | 0.8728 | 0.9610 | 0.9825 | 0.9216 | 0.9216 (50) | 31.0 | 3.9 | 0.35 | 4.4 | 256 | 50 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9262 | 0.8724 | 0.9609 | 0.9825 | 0.9216 | 0.9216 (50) | 43.7 | 4.8 | 0.43 | 4.9 | 256 | 50 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9261 | 0.8722 | 0.9608 | 0.9824 | 0.9185 | 0.9185 (50) | 34.2 | 5.6 | 0.38 | 4.8 | 256 | 50 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9260 | 0.8720 | 0.9608 | 0.9824 | 0.9192 | 0.9192 (50) | 34.2 | 5.4 | 0.37 | 4.8 | 256 | 50 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9252 | 0.8706 | 0.9603 | 0.9822 | 0.9228 | 0.9253 (45) | 32.7 | 11.5 | 0.50 | 6.6 | 256 | 50 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9251 | 0.8704 | 0.9602 | 0.9822 | 0.9189 | 0.9189 (50) | 43.7 | 5.1 | 0.44 | 5.1 | 256 | 50 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9236 | 0.8679 | 0.9594 | 0.9818 | 0.9189 | 0.9189 (50) | 11.8 | 9.8 | 0.58 | 3.5 | 512 | 50 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9163 | 0.8554 | 0.9553 | 0.9799 | 0.9106 | 0.9106 (50) | 20.4 | 15.9 | 0.37 | 2.8 | 256 | 50 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9158 | 0.8546 | 0.9550 | 0.9797 | 0.9041 | 0.9041 (50) | 34.2 | 5.3 | 0.39 | 4.9 | 256 | 50 |
| unet_rep_none_lv1 | unet | rep-none | 0.9142 | 0.8519 | 0.9541 | 0.9794 | 0.9055 | 0.9055 (50) | 25.8 | 3.9 | 0.35 | 4.5 | 256 | 50 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9138 | 0.8512 | 0.9538 | 0.9792 | 0.9025 | 0.9025 (50) | 34.2 | 5.0 | 0.38 | 4.7 | 256 | 50 |
| segformer_b2_cla | segformer-b2 | cla | 0.9107 | 0.8459 | 0.9520 | 0.9784 | 0.9087 | 0.9111 (45) | 20.4 | 16.8 | 0.39 | 2.9 | 256 | 50 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9098 | 0.8444 | 0.9516 | 0.9782 | 0.9051 | 0.9051 (50) | 11.8 | 8.8 | 0.22 | 1.8 | 256 | 50 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9088 | 0.8426 | 0.9510 | 0.9780 | 0.9039 | 0.9039 (50) | 32.7 | 7.3 | 0.44 | 5.7 | 256 | 50 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9070 | 0.8395 | 0.9499 | 0.9776 | 0.9039 | 0.9039 (50) | 32.7 | 8.5 | 0.45 | 6.2 | 256 | 50 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9067 | 0.8389 | 0.9497 | 0.9775 | 0.8996 | 0.8996 (50) | 32.7 | 8.9 | 0.46 | 6.3 | 256 | 50 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9066 | 0.8388 | 0.9497 | 0.9774 | 0.8963 | 0.8963 (50) | 32.7 | 11.0 | 0.49 | 6.4 | 256 | 50 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9062 | 0.8382 | 0.9495 | 0.9773 | 0.9016 | 0.9016 (50) | 32.7 | 9.3 | 0.49 | 6.3 | 256 | 50 |
| unet_512 | unet | none | 0.9052 | 0.8364 | 0.9489 | 0.9770 | 0.8954 | 0.8954 (50) | 31.0 | 9.0 | 1.34 | 12.1 | 512 | 50 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9051 | 0.8363 | 0.9488 | 0.9770 | 0.8984 | 0.8984 (50) | 11.8 | 9.7 | 0.24 | 1.8 | 256 | 50 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9050 | 0.8360 | 0.9487 | 0.9770 | 0.8974 | 0.8974 (50) | 32.7 | 8.9 | 0.46 | 6.3 | 256 | 50 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9047 | 0.8355 | 0.9486 | 0.9769 | 0.8928 | 0.8928 (50) | 32.7 | 8.9 | 0.47 | 6.3 | 256 | 50 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9045 | 0.8354 | 0.9485 | 0.9768 | 0.9017 | 0.9021 (40) | 11.8 | 9.1 | 0.23 | 1.8 | 256 | 50 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9045 | 0.8352 | 0.9485 | 0.9769 | 0.8958 | 0.8958 (50) | 20.0 | 6.3 | 0.39 | 5.3 | 256 | 50 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9023 | 0.8316 | 0.9472 | 0.9762 | 0.9005 | 0.9005 (50) | 16.4 | 9.7 | 0.23 | 1.8 | 256 | 50 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9018 | 0.8307 | 0.9469 | 0.9761 | 0.8976 | 0.8976 (50) | 11.8 | 9.7 | 0.23 | 1.9 | 256 | 50 |
| segformer_b1_cla | segformer-b1 | cla | 0.9012 | 0.8296 | 0.9465 | 0.9759 | 0.8993 | 0.8993 (50) | 11.8 | 9.2 | 0.23 | 1.8 | 256 | 50 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9001 | 0.8278 | 0.9459 | 0.9756 | 0.8992 | 0.8992 (50) | 11.8 | 11.3 | 0.28 | 2.2 | 256 | 50 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.8995 | 0.8268 | 0.9456 | 0.9755 | 0.8995 | 0.8995 (50) | 11.8 | 12.1 | 0.27 | 2.1 | 256 | 50 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.8994 | 0.8264 | 0.9455 | 0.9755 | 0.8899 | 0.8899 (50) | 32.6 | 9.7 | 0.71 | 9.2 | 256 | 50 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.8989 | 0.8257 | 0.9452 | 0.9753 | 0.8915 | 0.8915 (50) | 3.2 | 8.4 | 0.41 | 6.2 | 256 | 50 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.8987 | 0.8254 | 0.9451 | 0.9753 | 0.8958 | 0.8958 (50) | 11.8 | 10.1 | 0.25 | 1.9 | 256 | 50 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.8986 | 0.8252 | 0.9450 | 0.9753 | 0.8899 | 0.8899 (50) | 3.2 | 8.8 | 0.46 | 1.5 | 256 | 50 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.8985 | 0.8252 | 0.9450 | 0.9751 | 0.8943 | 0.8943 (50) | 11.8 | 12.0 | 0.27 | 1.9 | 256 | 50 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.8982 | 0.8245 | 0.9448 | 0.9752 | 0.8884 | 0.8884 (50) | 32.3 | 10.4 | 0.67 | 7.7 | 256 | 50 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.8972 | 0.8229 | 0.9442 | 0.9749 | 0.8980 | 0.8980 (50) | 11.8 | 12.7 | 0.29 | 2.0 | 256 | 50 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.8954 | 0.8201 | 0.9431 | 0.9742 | 0.8854 | 0.8854 (50) | 34.2 | 6.0 | 0.50 | 5.4 | 256 | 50 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.8927 | 0.8150 | 0.9415 | 0.9738 | 0.8893 | 0.8893 (50) | 3.2 | 8.7 | 0.22 | 1.2 | 256 | 50 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.8885 | 0.8080 | 0.9390 | 0.9725 | 0.8796 | 0.8796 (50) | 32.6 | 9.0 | 1.90 | 7.8 | 256 | 50 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.8852 | 0.8027 | 0.9371 | 0.9715 | 0.8747 | 0.8747 (50) | 32.3 | 13.1 | 0.66 | 9.3 | 256 | 50 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.8843 | 0.8005 | 0.9365 | 0.9717 | 0.8791 | 0.8791 (50) | 32.3 | 71.3 | 3.89 | 18.5 | 512 | 50 |
| segformer_b0_cla | segformer-b0 | cla | 0.8835 | 0.7998 | 0.9361 | 0.9710 | 0.8815 | 0.8815 (50) | 3.2 | 9.3 | 0.23 | 1.2 | 256 | 50 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.8830 | 0.7990 | 0.9357 | 0.9708 | 0.8720 | 0.8720 (50) | 32.3 | 12.3 | 0.63 | 9.1 | 256 | 50 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8666 | 0.7713 | 0.9258 | 0.9663 | 0.8539 | 0.8539 (50) | 20.0 | 4.2 | 0.35 | 4.9 | 256 | 50 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.8579 | 0.7570 | 0.9203 | 0.9635 | 0.8477 | 0.8477 (50) | 34.2 | 5.5 | 0.53 | 5.1 | 256 | 50 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8558 | 0.7526 | 0.9190 | 0.9636 | 0.8484 | 0.8484 (50) | 32.3 | 28.9 | 2.46 | 21.8 | 512 | 50 |
| segformer_b0_mha | segformer-b0 | mha | 0.8547 | 0.7514 | 0.9183 | 0.9627 | 0.8535 | 0.8535 (50) | 4.1 | 7.2 | 0.19 | **1.0** | 256 | 50 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.7933 | 0.6495 | 0.8775 | 0.9437 | 0.7817 | 0.7817 (50) | 18.6 | 4.7 | 0.38 | 5.7 | 256 | 50 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7644 | 0.6025 | 0.8568 | 0.9337 | 0.7607 | 0.7607 (50) | 32.2 | 26.6 | 1.79 | 27.0 | 256 | 50 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.7642 | 0.6052 | 0.8571 | 0.9313 | 0.7668 | 0.7668 (50) | 15.1 | 7.3 | 0.49 | 2.9 | 512 | 50 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7636 | 0.6010 | 0.8562 | 0.9335 | 0.7617 | 0.7617 (50) | 32.2 | 29.2 | 1.66 | 26.0 | 256 | 50 |
| segformer_b2_mha | segformer-b2 | mha | 0.7517 | 0.5829 | 0.8475 | 0.9285 | 0.7429 | 0.7429 (50) | 27.6 | 12.6 | 0.31 | 2.4 | 256 | 50 |
| segformer_b1_mha | segformer-b1 | mha | 0.7476 | 0.5755 | 0.8444 | 0.9277 | 0.7387 | 0.7387 (50) | 15.1 | 7.3 | 0.19 | 1.6 | 256 | 50 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7372 | 0.5581 | 0.8363 | 0.9243 | 0.7321 | 0.7321 (50) | 32.2 | 101.4 | 10.87 | 14.5 | 512 | 50 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6384 | 0.4017 | 0.7533 | 0.8849 | 0.6349 | 0.6349 (50) | 18.2 | 6.2 | 0.58 | 10.4 | 256 | 50 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | mDice | pix acc | val | best val (ep) | params (M) | ms/img | train h | peak GiB | px | epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pspnet_rep_mha | pspnet | rep-mha | **0.9802** | **0.9740** | **0.9900** | **0.9910** | 0.9899 | 0.9899 (80) | 28.8 | 7.5 | 0.26 | 3.0 | 256 | 80 |
| pspnet_cla | pspnet | cla | 0.9793 | 0.9728 | 0.9895 | 0.9906 | 0.9887 | 0.9887 (70) | 49.8 | 8.3 | 0.45 | 3.5 | 256 | 80 |
| pspnet_mha | pspnet | mha | 0.9792 | 0.9728 | 0.9895 | 0.9905 | 0.9878 | 0.9882 (75) | 49.8 | 8.4 | 0.45 | 3.5 | 256 | 80 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9792 | 0.9727 | 0.9895 | 0.9905 | 0.9870 | 0.9886 (55) | 26.4 | 8.2 | 0.22 | 2.0 | 256 | 80 |
| pspnet | pspnet | none | 0.9790 | 0.9725 | 0.9894 | 0.9904 | 0.9877 | 0.9877 (80) | 46.6 | 7.6 | 0.41 | 3.5 | 256 | 80 |
| deeplabv3plus | deeplabv3plus | none | 0.9789 | 0.9723 | 0.9893 | 0.9904 | 0.9876 | 0.9877 (75) | 40.3 | 7.7 | 0.21 | 2.1 | 256 | 80 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9788 | 0.9721 | 0.9893 | 0.9903 | 0.9892 | 0.9892 (80) | 26.4 | 8.0 | 0.20 | 1.9 | 256 | 80 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9785 | 0.9718 | 0.9891 | 0.9902 | 0.9890 | 0.9890 (80) | 28.8 | 8.1 | 0.27 | 3.3 | 256 | 80 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9783 | 0.9715 | 0.9890 | 0.9901 | 0.9893 | 0.9893 (80) | 26.4 | 8.4 | 0.21 | 1.9 | 256 | 80 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9782 | 0.9714 | 0.9890 | 0.9901 | 0.9878 | 0.9878 (80) | 25.9 | 6.9 | 0.21 | 1.8 | 256 | 80 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9780 | 0.9711 | 0.9888 | 0.9899 | 0.9876 | 0.9888 (40) | 41.1 | 8.0 | 0.22 | 2.1 | 256 | 80 |
| pspnet_rep_none | pspnet | rep-none | 0.9776 | 0.9706 | 0.9887 | 0.9898 | 0.9864 | 0.9869 (75) | 26.7 | 6.5 | 0.22 | 2.7 | 256 | 80 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9773 | 0.9703 | 0.9885 | 0.9897 | 0.9875 | 0.9880 (55) | 41.1 | 8.3 | 0.22 | 2.1 | 256 | 80 |
| fcn8s | fcn8s | none | 0.9771 | 0.9699 | 0.9884 | 0.9895 | 0.9845 | 0.9845 (80) | 33.0 | 6.2 | 0.16 | 1.5 | 256 | 80 |
| segnet | segnet | none | 0.9745 | 0.9666 | 0.9871 | 0.9884 | 0.9819 | 0.9822 (75) | 29.4 | **3.8** | 0.30 | 3.6 | 256 | 80 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9552 | 0.9415 | 0.9770 | 0.9793 | 0.9634 | 0.9634 (80) | 47.6 | 7.2 | 0.47 | 6.3 | 256 | 80 |
| unet_mhla | unet | mhla | 0.9532 | 0.9388 | 0.9760 | 0.9783 | 0.9603 | 0.9603 (80) | 43.7 | 4.9 | 0.38 | 4.8 | 256 | 80 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9532 | 0.9388 | 0.9760 | 0.9783 | 0.9638 | 0.9638 (80) | 47.6 | 7.5 | 0.48 | 6.4 | 256 | 80 |
| unet_cla | unet | cla | 0.9521 | 0.9375 | 0.9754 | 0.9778 | 0.9636 | 0.9636 (80) | 43.7 | 4.9 | 0.38 | 4.8 | 256 | 80 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9491 | 0.9336 | 0.9738 | 0.9764 | 0.9607 | 0.9609 (75) | 47.6 | 6.9 | 0.48 | 5.9 | 256 | 80 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9471 | 0.9310 | 0.9728 | 0.9754 | 0.9546 | 0.9546 (80) | 32.7 | 9.5 | 0.48 | 6.5 | 256 | 80 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9463 | 0.9301 | 0.9724 | 0.9750 | 0.9519 | 0.9519 (65) | 32.7 | 11.5 | 0.50 | 6.6 | 256 | 80 |
| unet_mha | unet | mha | 0.9459 | 0.9296 | 0.9722 | 0.9748 | 0.9533 | 0.9533 (80) | 43.7 | 4.5 | 0.38 | 4.7 | 256 | 80 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9457 | 0.9291 | 0.9720 | 0.9748 | 0.9556 | 0.9556 (80) | 34.2 | 5.5 | 0.37 | 4.8 | 256 | 80 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9449 | 0.9283 | 0.9716 | 0.9743 | 0.9561 | 0.9561 (80) | 11.8 | 9.3 | 0.55 | 3.4 | 512 | 80 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9448 | 0.9281 | 0.9716 | 0.9743 | 0.9562 | 0.9562 (80) | 34.2 | 5.8 | 0.38 | 4.8 | 256 | 80 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9442 | 0.9273 | 0.9712 | 0.9740 | 0.9523 | 0.9523 (80) | 20.4 | 15.6 | 0.36 | 2.8 | 256 | 80 |
| unet_kvt | unet | kvt-top64 | 0.9434 | 0.9264 | 0.9708 | 0.9736 | 0.9508 | 0.9516 (75) | 43.7 | 4.9 | 0.39 | 4.8 | 256 | 80 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9433 | 0.9262 | 0.9707 | 0.9736 | 0.9470 | 0.9470 (80) | 43.7 | 5.1 | 0.43 | 5.1 | 256 | 80 |
| unet | unet | none | 0.9426 | 0.9252 | 0.9704 | 0.9732 | 0.9489 | 0.9497 (75) | 31.0 | 4.0 | 0.34 | 4.4 | 256 | 80 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9419 | 0.9245 | 0.9700 | 0.9729 | 0.9503 | 0.9503 (80) | 43.7 | 4.9 | 0.43 | 4.9 | 256 | 80 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9409 | 0.9231 | 0.9695 | 0.9724 | 0.9497 | 0.9497 (80) | 43.7 | 5.0 | 0.43 | 4.7 | 256 | 80 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9394 | 0.9210 | 0.9686 | 0.9717 | 0.9418 | 0.9418 (80) | 11.8 | 8.8 | 0.22 | 1.8 | 256 | 80 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9379 | 0.9193 | 0.9679 | 0.9709 | 0.9479 | 0.9493 (75) | 32.7 | 7.3 | 0.44 | 5.7 | 256 | 80 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.9378 | 0.9191 | 0.9678 | 0.9708 | 0.9412 | 0.9417 (75) | 32.6 | 9.2 | 0.71 | 9.2 | 256 | 80 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9365 | 0.9174 | 0.9671 | 0.9703 | 0.9442 | 0.9442 (80) | 11.8 | 9.9 | 0.57 | 3.5 | 512 | 80 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9358 | 0.9165 | 0.9668 | 0.9699 | 0.9435 | 0.9435 (80) | 32.7 | 11.2 | 0.48 | 6.4 | 256 | 80 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9348 | 0.9153 | 0.9662 | 0.9694 | 0.9348 | 0.9348 (80) | 34.2 | 5.3 | 0.39 | 4.9 | 256 | 80 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9334 | 0.9133 | 0.9655 | 0.9688 | 0.9390 | 0.9390 (80) | 34.2 | 5.2 | 0.37 | 4.7 | 256 | 80 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9326 | 0.9124 | 0.9650 | 0.9683 | 0.9404 | 0.9404 (80) | 32.7 | 9.0 | 0.46 | 6.3 | 256 | 80 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9320 | 0.9116 | 0.9647 | 0.9681 | 0.9437 | 0.9437 (80) | 20.0 | 6.3 | 0.39 | 5.3 | 256 | 80 |
| unet_rep_none_lv1 | unet | rep-none | 0.9306 | 0.9099 | 0.9639 | 0.9673 | 0.9355 | 0.9355 (80) | 25.8 | 4.0 | 0.35 | 4.5 | 256 | 80 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9305 | 0.9098 | 0.9639 | 0.9673 | 0.9445 | 0.9445 (80) | 32.7 | 9.1 | 0.46 | 6.3 | 256 | 80 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9304 | 0.9096 | 0.9638 | 0.9673 | 0.9394 | 0.9394 (80) | 32.7 | 9.2 | 0.49 | 6.3 | 256 | 80 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9301 | 0.9093 | 0.9637 | 0.9671 | 0.9402 | 0.9402 (80) | 32.7 | 8.5 | 0.45 | 6.2 | 256 | 80 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9292 | 0.9082 | 0.9632 | 0.9667 | 0.9384 | 0.9384 (80) | 32.7 | 8.8 | 0.46 | 6.3 | 256 | 80 |
| segformer_b2_cla | segformer-b2 | cla | 0.9281 | 0.9067 | 0.9626 | 0.9662 | 0.9380 | 0.9380 (80) | 20.4 | 17.0 | 0.39 | 2.9 | 256 | 80 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.9256 | 0.9036 | 0.9612 | 0.9648 | 0.9386 | 0.9386 (80) | 3.2 | 8.3 | 0.40 | 6.2 | 256 | 80 |
| unet_512 | unet | none | 0.9237 | 0.9010 | 0.9602 | 0.9639 | 0.9343 | 0.9343 (80) | 31.0 | 9.4 | 1.32 | 12.1 | 512 | 80 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9236 | 0.9011 | 0.9601 | 0.9639 | 0.9315 | 0.9315 (80) | 11.8 | 9.9 | 0.24 | 1.9 | 256 | 80 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9235 | 0.9009 | 0.9601 | 0.9639 | 0.9319 | 0.9325 (75) | 16.4 | 9.9 | 0.23 | 1.8 | 256 | 80 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9214 | 0.8984 | 0.9589 | 0.9627 | 0.9284 | 0.9334 (75) | 11.8 | 9.8 | 0.24 | 1.8 | 256 | 80 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.9206 | 0.8971 | 0.9585 | 0.9624 | 0.9325 | 0.9325 (80) | 3.2 | 8.7 | 0.22 | 1.2 | 256 | 80 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.9202 | 0.8967 | 0.9583 | 0.9622 | 0.9351 | 0.9367 (75) | 3.2 | 8.9 | 0.40 | 1.5 | 256 | 80 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9184 | 0.8945 | 0.9573 | 0.9613 | 0.9222 | 0.9258 (75) | 11.8 | 12.6 | 0.28 | 2.0 | 256 | 80 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9176 | 0.8936 | 0.9568 | 0.9608 | 0.9179 | 0.9231 (70) | 11.8 | 9.8 | 0.23 | 1.9 | 256 | 80 |
| segformer_b1_cla | segformer-b1 | cla | 0.9175 | 0.8935 | 0.9568 | 0.9607 | 0.9206 | 0.9208 (70) | 11.8 | 9.3 | 0.23 | 1.8 | 256 | 80 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9162 | 0.8917 | 0.9561 | 0.9601 | 0.9200 | 0.9200 (80) | 11.8 | 9.3 | 0.23 | 1.8 | 256 | 80 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.9156 | 0.8910 | 0.9558 | 0.9598 | 0.9185 | 0.9214 (70) | 34.2 | 6.1 | 0.51 | 5.4 | 256 | 80 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9140 | 0.8890 | 0.9549 | 0.9590 | 0.9236 | 0.9245 (70) | 11.8 | 11.6 | 0.28 | 2.2 | 256 | 80 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.9109 | 0.8852 | 0.9532 | 0.9575 | 0.9207 | 0.9207 (80) | 32.6 | 8.8 | 1.95 | 7.8 | 256 | 80 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.9101 | 0.8840 | 0.9527 | 0.9571 | 0.9236 | 0.9236 (80) | 32.3 | 12.1 | 0.62 | 9.1 | 256 | 80 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.9099 | 0.8831 | 0.9526 | 0.9572 | 0.9183 | 0.9183 (80) | 32.3 | 71.4 | 3.83 | 18.5 | 512 | 80 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.9093 | 0.8831 | 0.9523 | 0.9566 | 0.9087 | 0.9118 (70) | 34.2 | 5.6 | 0.54 | 5.1 | 256 | 80 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.9081 | 0.8816 | 0.9517 | 0.9561 | 0.9201 | 0.9201 (80) | 32.3 | 10.4 | 0.66 | 7.7 | 256 | 80 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9054 | 0.8784 | 0.9501 | 0.9545 | 0.9106 | 0.9114 (70) | 11.8 | 12.1 | 0.27 | 1.9 | 256 | 80 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.9035 | 0.8757 | 0.9491 | 0.9537 | 0.9170 | 0.9170 (80) | 32.3 | 12.8 | 0.64 | 9.3 | 256 | 80 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9021 | 0.8746 | 0.9483 | 0.9528 | 0.9139 | 0.9160 (70) | 11.8 | 12.1 | 0.27 | 2.1 | 256 | 80 |
| segformer_b0_cla | segformer-b0 | cla | 0.8991 | 0.8702 | 0.9466 | 0.9514 | 0.9025 | 0.9025 (80) | 3.2 | 9.4 | 0.23 | 1.2 | 256 | 80 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8943 | 0.8645 | 0.9439 | 0.9489 | 0.8974 | 0.8974 (80) | 20.0 | 4.4 | 0.35 | 4.9 | 256 | 80 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8809 | 0.8468 | 0.9364 | 0.9422 | 0.8917 | 0.8917 (80) | 32.3 | 28.9 | 2.43 | 21.8 | 512 | 80 |
| segformer_b0_mha | segformer-b0 | mha | 0.8354 | 0.7934 | 0.9098 | 0.9167 | 0.8443 | 0.8443 (80) | 4.1 | 7.2 | 0.19 | **1.0** | 256 | 80 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.8313 | 0.7895 | 0.9073 | 0.9140 | 0.8300 | 0.8306 (65) | 18.6 | 4.8 | 0.38 | 5.7 | 256 | 80 |
| segformer_b2_mha | segformer-b2 | mha | 0.8212 | 0.7761 | 0.9012 | 0.9087 | 0.8238 | 0.8238 (80) | 27.6 | 12.7 | 0.30 | 2.4 | 256 | 80 |
| segformer_b1_mha | segformer-b1 | mha | 0.7958 | 0.7476 | 0.8855 | 0.8933 | 0.7947 | 0.7968 (60) | 15.1 | 7.3 | 0.19 | 1.6 | 256 | 80 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7884 | 0.7339 | 0.8807 | 0.8904 | 0.7809 | 0.7827 (75) | 32.2 | 46.5 | 1.63 | 26.0 | 256 | 80 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7582 | 0.6973 | 0.8611 | 0.8723 | 0.7490 | 0.7490 (80) | 32.2 | 26.7 | 1.76 | 27.0 | 256 | 80 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7166 | 0.6498 | 0.8331 | 0.8455 | 0.6975 | 0.6975 (80) | 32.2 | 101.4 | 10.69 | 14.5 | 512 | 80 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6818 | 0.6200 | 0.8092 | 0.8192 | 0.6744 | 0.6744 (80) | 18.2 | 6.2 | 0.57 | 10.4 | 256 | 80 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.6326 | 0.5699 | 0.7731 | 0.7829 | 0.6242 | 0.6317 (70) | 15.1 | 7.4 | 0.49 | 2.9 | 512 | 80 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | mDice | pix acc | val | best val (ep) | params (M) | ms/img | train h | peak GiB | px | epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | deeplabv3plus | none | **0.7612** | - | **0.8545** | **0.9449** | 0.7404 | 0.7513 (60) | 40.4 | 7.8 | 0.11 | 2.1 | 256 | 100 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.7549 | - | 0.8499 | 0.9438 | 0.7451 | 0.7521 (95) | 26.4 | 8.2 | 0.11 | 1.9 | 256 | 100 |
| pspnet_mha | pspnet | mha | 0.7548 | - | 0.8495 | 0.9442 | 0.7204 | 0.7218 (85) | 49.8 | 8.4 | 0.23 | 3.5 | 256 | 100 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.7542 | - | 0.8500 | 0.9432 | 0.7288 | 0.7357 (55) | 26.4 | 8.7 | 0.11 | 2.0 | 256 | 100 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.7532 | - | 0.8497 | 0.9412 | 0.7466 | 0.7488 (90) | 41.2 | 8.5 | 0.12 | 2.2 | 256 | 100 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.7524 | - | 0.8482 | 0.9423 | 0.7380 | 0.7455 (70) | 26.4 | 8.4 | 0.11 | 2.0 | 256 | 100 |
| pspnet_rep_mha | pspnet | rep-mha | 0.7521 | - | 0.8459 | 0.9436 | 0.7317 | 0.7398 (85) | 28.8 | 7.5 | 0.14 | 3.2 | 256 | 100 |
| pspnet_rep_cla | pspnet | rep-cla | 0.7515 | - | 0.8466 | 0.9431 | 0.7388 | 0.7436 (60) | 28.8 | 8.3 | 0.14 | 3.4 | 256 | 100 |
| pspnet_cla | pspnet | cla | 0.7499 | - | 0.8452 | 0.9426 | 0.7020 | 0.7127 (85) | 49.8 | 8.6 | 0.23 | 3.6 | 256 | 100 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.7472 | - | 0.8457 | 0.9411 | 0.7626 | 0.7626 (100) | 41.2 | 8.3 | 0.11 | 2.2 | 256 | 100 |
| pspnet | pspnet | none | 0.7355 | - | 0.8359 | 0.9402 | 0.6970 | 0.7054 (50) | 46.6 | 7.7 | 0.21 | 3.5 | 256 | 100 |
| fcn8s | fcn8s | none | 0.7063 | - | 0.8150 | 0.9321 | 0.6642 | 0.6770 (75) | 33.0 | 6.4 | 0.09 | 1.7 | 256 | 100 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.6915 | - | 0.8055 | 0.9296 | 0.6632 | 0.6718 (45) | 25.9 | 7.0 | 0.10 | 1.9 | 256 | 100 |
| pspnet_rep_none | pspnet | rep-none | 0.6767 | - | 0.7944 | 0.9264 | 0.6471 | 0.6512 (55) | 26.7 | 6.7 | 0.12 | 2.9 | 256 | 100 |
| segnet | segnet | none | 0.6342 | - | 0.7617 | 0.9174 | 0.6099 | 0.6124 (85) | 29.5 | **3.9** | 0.16 | 3.6 | 256 | 100 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.2815 | - | 0.4139 | 0.7925 | 0.2750 | 0.2750 (100) | 11.8 | 9.5 | 0.29 | 3.7 | 512 | 100 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.2368 | - | 0.3586 | 0.7726 | 0.2302 | 0.2389 (95) | 20.4 | 16.2 | 0.19 | 3.0 | 256 | 100 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.2282 | - | 0.3462 | 0.7697 | 0.2245 | 0.2281 (85) | 11.8 | 9.1 | 0.11 | 2.0 | 256 | 100 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.2216 | - | 0.3388 | 0.7662 | 0.2423 | 0.2423 (100) | 11.8 | 13.1 | 0.15 | 2.1 | 256 | 100 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.2165 | - | 0.3293 | 0.7617 | 0.1872 | 0.1966 (85) | 3.3 | 9.1 | 0.12 | 1.3 | 256 | 100 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.2155 | - | 0.3296 | 0.7683 | 0.2258 | 0.2321 (95) | 11.8 | 10.4 | 0.13 | 2.1 | 256 | 100 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.2048 | - | 0.3002 | 0.7856 | 0.1652 | 0.1834 (95) | 47.6 | 7.4 | 0.24 | 6.3 | 256 | 100 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.2008 | - | 0.3082 | 0.7499 | 0.1983 | 0.1983 (100) | 11.8 | 9.9 | 0.30 | 3.8 | 512 | 100 |
| unet_cla_lv3 | unet | cla-lv3 | 0.1984 | - | 0.2897 | 0.7862 | 0.1742 | 0.1808 (90) | 47.6 | 7.7 | 0.24 | 6.4 | 256 | 100 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.1967 | - | 0.3024 | 0.7505 | 0.1683 | 0.1772 (85) | 3.3 | 8.8 | 0.21 | 6.3 | 256 | 100 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.1927 | - | 0.2962 | 0.7503 | 0.1682 | 0.1758 (90) | 3.2 | 9.2 | 0.23 | 1.6 | 256 | 100 |
| segformer_b2_cla | segformer-b2 | cla | 0.1912 | - | 0.2974 | 0.7472 | 0.1963 | 0.1989 (75) | 20.4 | 16.9 | 0.20 | 3.0 | 256 | 100 |
| unet_mha_lv3 | unet | mha-lv3 | 0.1843 | - | 0.2707 | 0.7817 | 0.1641 | 0.1778 (75) | 47.6 | 7.0 | 0.25 | 5.9 | 256 | 100 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.1810 | - | 0.2822 | 0.7421 | 0.1864 | 0.1864 (100) | 11.8 | 9.6 | 0.12 | 1.9 | 256 | 100 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.1796 | - | 0.2799 | 0.7439 | 0.2136 | 0.2168 (85) | 11.8 | 12.3 | 0.14 | 2.2 | 256 | 100 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.1788 | - | 0.2778 | 0.7476 | 0.1962 | 0.1962 (100) | 11.8 | 12.3 | 0.14 | 2.1 | 256 | 100 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.1746 | - | 0.2558 | 0.7764 | 0.1610 | 0.1610 (100) | 20.0 | 6.4 | 0.20 | 5.3 | 256 | 100 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.1745 | - | 0.2721 | 0.7391 | 0.1702 | 0.1702 (100) | 11.8 | 10.2 | 0.12 | 2.0 | 256 | 100 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.1740 | - | 0.2610 | 0.7630 | 0.1517 | 0.1517 (100) | 32.3 | 12.1 | 0.31 | 9.2 | 256 | 100 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.1731 | - | 0.2687 | 0.7450 | 0.1683 | 0.1683 (100) | 11.8 | 10.2 | 0.12 | 2.0 | 256 | 100 |
| unet_mhla | unet | mhla | 0.1730 | - | 0.2515 | 0.7890 | 0.1649 | 0.1649 (100) | 43.7 | 5.0 | 0.19 | 4.8 | 256 | 100 |
| segformer_b1_cla | segformer-b1 | cla | 0.1725 | - | 0.2690 | 0.7378 | 0.1767 | 0.1851 (75) | 11.8 | 9.4 | 0.12 | 2.0 | 256 | 100 |
| unet_rep_none_lv1 | unet | rep-none | 0.1694 | - | 0.2491 | 0.7816 | 0.1664 | 0.1664 (100) | 25.8 | 4.1 | 0.18 | 4.5 | 256 | 100 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.1672 | - | 0.2513 | 0.7636 | 0.1578 | 0.1609 (80) | 32.3 | 12.7 | 0.33 | 9.4 | 256 | 100 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.1660 | - | 0.2588 | 0.7415 | 0.1648 | 0.1648 (100) | 16.4 | 10.2 | 0.12 | 1.9 | 256 | 100 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.1638 | - | 0.2429 | 0.7728 | 0.1519 | 0.1630 (90) | 32.7 | 9.7 | 0.24 | 6.5 | 256 | 100 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.1608 | - | 0.2497 | 0.7416 | 0.1612 | 0.1612 (100) | 11.8 | 11.8 | 0.14 | 2.4 | 256 | 100 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.1591 | - | 0.2384 | 0.7612 | 0.1459 | 0.1459 (100) | 32.3 | 10.7 | 0.34 | 7.7 | 256 | 100 |
| segformer_b0_cla | segformer-b0 | cla | 0.1575 | - | 0.2458 | 0.7445 | 0.1407 | 0.1407 (100) | 3.3 | 9.7 | 0.12 | 1.3 | 256 | 100 |
| unet_cla | unet | cla | 0.1564 | - | 0.2281 | 0.7840 | 0.1412 | 0.1412 (100) | 43.7 | 5.1 | 0.19 | 4.8 | 256 | 100 |
| unet | unet | none | 0.1543 | - | 0.2221 | 0.7859 | 0.1561 | 0.1561 (100) | 31.0 | 4.1 | 0.18 | 4.5 | 256 | 100 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.1502 | - | 0.2205 | 0.7751 | 0.1609 | 0.1664 (95) | 32.7 | 11.9 | 0.25 | 6.6 | 256 | 100 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.1478 | - | 0.2160 | 0.7752 | 0.1533 | 0.1533 (100) | 34.2 | 5.9 | 0.19 | 4.9 | 256 | 100 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.1441 | - | 0.2122 | 0.7721 | 0.1491 | 0.1491 (100) | 32.7 | 9.2 | 0.23 | 6.4 | 256 | 100 |
| unet_kvt | unet | kvt-top64 | 0.1426 | - | 0.2097 | 0.7681 | 0.1541 | 0.1541 (100) | 43.7 | 5.2 | 0.20 | 4.8 | 256 | 100 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.1365 | - | 0.1990 | 0.7711 | 0.1337 | 0.1337 (100) | 34.2 | 5.6 | 0.19 | 4.9 | 256 | 100 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.1353 | - | 0.1997 | 0.7644 | 0.1277 | 0.1277 (100) | 32.7 | 9.4 | 0.36 | 9.3 | 256 | 100 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.1344 | - | 0.1981 | 0.7648 | 0.1352 | 0.1375 (95) | 32.7 | 8.8 | 0.23 | 6.3 | 256 | 100 |
| unet_convnn | unet | convnn-k9-depthwise | 0.1336 | - | 0.1972 | 0.7678 | 0.1443 | 0.1443 (100) | 43.7 | 5.2 | 0.22 | 5.0 | 256 | 100 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.1336 | - | 0.1998 | 0.7664 | 0.1408 | 0.1408 (100) | 20.0 | 4.4 | 0.18 | 4.9 | 256 | 100 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.1334 | - | 0.1952 | 0.7685 | 0.1300 | 0.1300 (100) | 43.7 | 5.6 | 0.22 | 5.1 | 256 | 100 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.1330 | - | 0.1957 | 0.7673 | 0.1201 | 0.1243 (90) | 32.7 | 9.6 | 0.25 | 6.4 | 256 | 100 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.1291 | - | 0.1900 | 0.7664 | 0.1291 | 0.1291 (100) | 32.7 | 9.1 | 0.23 | 6.4 | 256 | 100 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.1279 | - | 0.1849 | 0.7746 | 0.1255 | 0.1255 (100) | 43.7 | 5.6 | 0.23 | 4.7 | 256 | 100 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.1274 | - | 0.1869 | 0.7655 | 0.1148 | 0.1184 (95) | 32.7 | 9.1 | 0.24 | 6.4 | 256 | 100 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.1261 | - | 0.1867 | 0.7613 | 0.1185 | 0.1185 (100) | 32.7 | 11.4 | 0.25 | 6.5 | 256 | 100 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.1244 | - | 0.1905 | 0.7434 | 0.1236 | 0.1236 (100) | 32.3 | 29.3 | 1.22 | 21.9 | 512 | 100 |
| unet_mha | unet | mha | 0.1235 | - | 0.1772 | 0.7727 | 0.1086 | 0.1086 (100) | 43.7 | 4.7 | 0.19 | 4.7 | 256 | 100 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.1224 | - | 0.1814 | 0.7589 | 0.1204 | 0.1204 (100) | 32.7 | 7.4 | 0.22 | 5.7 | 256 | 100 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.1172 | - | 0.1726 | 0.7575 | 0.1023 | 0.1044 (95) | 34.2 | 5.1 | 0.19 | 4.7 | 256 | 100 |
| unet_512 | unet | none | 0.1110 | - | 0.1584 | 0.7726 | 0.1031 | 0.1031 (100) | 31.0 | 9.6 | 0.67 | 12.1 | 512 | 100 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.1083 | - | 0.1649 | 0.7367 | 0.1242 | 0.1307 (95) | 32.3 | 71.6 | 1.91 | 18.6 | 512 | 100 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.1053 | - | 0.1561 | 0.7543 | 0.1021 | 0.1023 (90) | 34.2 | 6.3 | 0.26 | 5.4 | 256 | 100 |
| segformer_b0_mha | segformer-b0 | mha | 0.1036 | - | 0.1611 | 0.7315 | 0.0901 | 0.0901 (100) | 4.1 | 7.3 | 0.10 | **1.1** | 256 | 100 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.1020 | - | 0.1493 | 0.7530 | 0.0988 | 0.0988 (100) | 32.6 | 8.8 | 0.91 | 7.8 | 256 | 100 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.1020 | - | 0.1496 | 0.7538 | 0.0942 | 0.0946 (95) | 34.2 | 5.5 | 0.20 | 4.9 | 256 | 100 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.1006 | - | 0.1587 | 0.7181 | 0.0975 | 0.0990 (85) | 32.2 | 29.2 | 0.81 | 26.1 | 256 | 100 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.0947 | - | 0.1389 | 0.7501 | 0.0902 | 0.0902 (100) | 34.2 | 5.9 | 0.27 | 5.2 | 256 | 100 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.0920 | - | 0.1421 | 0.7169 | 0.0915 | 0.0946 (85) | 32.2 | 26.8 | 0.88 | 27.0 | 256 | 100 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.0851 | - | 0.1318 | 0.7225 | 0.0762 | 0.0774 (80) | 32.2 | 101.6 | 5.32 | 14.6 | 512 | 100 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.0767 | - | 0.1108 | 0.7468 | 0.0765 | 0.0766 (95) | 18.6 | 4.9 | 0.19 | 5.8 | 256 | 100 |
| segformer_b2_mha | segformer-b2 | mha | 0.0528 | - | 0.0728 | 0.7353 | 0.0504 | 0.0538 (90) | 27.6 | 12.5 | 0.16 | 2.5 | 256 | 100 |
| segformer_b1_mha | segformer-b1 | mha | 0.0473 | - | 0.0628 | 0.7351 | 0.0423 | 0.0426 (95) | 15.1 | 7.3 | 0.10 | 1.7 | 256 | 100 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.0403 | - | 0.0500 | 0.7344 | 0.0398 | 0.0400 (80) | 18.2 | 6.2 | 0.29 | 10.4 | 256 | 100 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.0372 | - | 0.0445 | 0.7346 | 0.0370 | 0.0392 (60) | 15.1 | 7.6 | 0.30 | 3.2 | 512 | 100 |

## 4. Convolutions replaced by attention (`--attn-mode replace`)

U-Net: mIoU by the attention in the replaced stages (rows) and how many of the lowest-resolution levels were replaced (columns). `none` = the same stages without spatial mixing.

### CUB-200-2011

Plain unet (no attention): mIoU 0.9265

| attention | lv1 (1/16) | lv2 (+1/8) | lv3 (+1/4) | lv5 (all) |
|---|---|---|---|---|
| none | 0.9142 | 0.8666 | 0.7933 | 0.6384 |
| mha | 0.9138 | **0.9088** | **0.8982** | - |
| mhla | 0.9260 | 0.9070 | 0.8830 | 0.7636 |
| cla | **0.9261** | 0.9050 | 0.8852 | **0.7644** |
| kvt | 0.9158 | 0.8994 | - | - |
| convnn | 0.8579 | 0.8885 | - | - |
| convnn-sampled | 0.8954 | - | - | - |

Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:

| model | original | none | mha | cla | convnn |
|---|---|---|---|---|---|
| deeplabv3plus | **0.9517** | **0.9518** | **0.9521** | **0.9516** | **0.9521** |
| pspnet | 0.9475 | 0.9468 | 0.9473 | 0.9470 | - |

### Oxford-IIIT Pet

Plain unet (no attention): mIoU 0.9426

| attention | lv1 (1/16) | lv2 (+1/8) | lv3 (+1/4) | lv5 (all) |
|---|---|---|---|---|
| none | 0.9306 | 0.8943 | 0.8313 | 0.6818 |
| mha | 0.9334 | **0.9379** | 0.9081 | - |
| mhla | **0.9457** | 0.9301 | **0.9101** | **0.7884** |
| cla | 0.9448 | 0.9326 | 0.9035 | 0.7582 |
| kvt | 0.9348 | 0.9378 | - | - |
| convnn | 0.9093 | 0.9109 | - | - |
| convnn-sampled | 0.9156 | - | - | - |

Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:

| model | original | none | mha | cla | convnn |
|---|---|---|---|---|---|
| deeplabv3plus | 0.9789 | **0.9782** | 0.9788 | 0.9783 | **0.9792** |
| pspnet | **0.9790** | 0.9776 | **0.9802** | **0.9785** | - |

### Pascal VOC 2012 (val)

Plain unet (no attention): mIoU 0.1543

| attention | lv1 (1/16) | lv2 (+1/8) | lv3 (+1/4) | lv5 (all) |
|---|---|---|---|---|
| none | **0.1694** | 0.1336 | 0.0767 | 0.0403 |
| mha | 0.1172 | 0.1224 | 0.1591 | - |
| mhla | 0.1365 | 0.1344 | **0.1740** | **0.1006** |
| cla | 0.1478 | 0.1291 | 0.1672 | 0.0920 |
| kvt | 0.1020 | **0.1353** | - | - |
| convnn | 0.0947 | 0.1020 | - | - |
| convnn-sampled | 0.1053 | - | - | - |

Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:

| model | original | none | mha | cla | convnn |
|---|---|---|---|---|---|
| deeplabv3plus | **0.7612** | **0.6915** | **0.7549** | **0.7542** | **0.7524** |
| pspnet | 0.7355 | 0.6767 | 0.7521 | 0.7515 | - |

## 5. Attention added after the convolutions (`--attn-mode insert`)

U-Net: attention after the bottleneck (lv1) and after the decoder stages down to the given level.

### CUB-200-2011

Plain unet (no attention): mIoU 0.9265

| attention | lv1 (1/16) | lv3 (+1/4) |
|---|---|---|
| mha | 0.9278 | 0.9288 |
| mhla | 0.9340 | 0.9335 |
| cla | **0.9343** | **0.9335** |
| kvt | 0.9283 | - |
| convnn | 0.9262 | - |
| convnn-sampled | 0.9251 | - |
| convnn-fast | 0.9281 | - |

Models with pretrained backbones (`none` = the original model):

| model | none | mha | cla |
|---|---|---|---|
| deeplabv3plus | **0.9517** | **0.9516** | **0.9517** |
| fcn8s | 0.9428 | - | - |
| pspnet | 0.9475 | 0.9482 | 0.9480 |
| segnet | 0.9514 | - | - |

### Oxford-IIIT Pet

Plain unet (no attention): mIoU 0.9426

| attention | lv1 (1/16) | lv3 (+1/4) |
|---|---|---|
| mha | 0.9459 | 0.9491 |
| mhla | **0.9532** | **0.9552** |
| cla | 0.9521 | 0.9532 |
| kvt | 0.9434 | - |
| convnn | 0.9419 | - |
| convnn-sampled | 0.9433 | - |
| convnn-fast | 0.9409 | - |

Models with pretrained backbones (`none` = the original model):

| model | none | mha | cla |
|---|---|---|---|
| deeplabv3plus | 0.9789 | 0.9780 | 0.9773 |
| fcn8s | 0.9771 | - | - |
| pspnet | **0.9790** | **0.9792** | **0.9793** |
| segnet | 0.9745 | - | - |

### Pascal VOC 2012 (val)

Plain unet (no attention): mIoU 0.1543

| attention | lv1 (1/16) | lv3 (+1/4) |
|---|---|---|
| mha | 0.1235 | 0.1843 |
| mhla | **0.1730** | **0.2048** |
| cla | 0.1564 | 0.1984 |
| kvt | 0.1426 | - |
| convnn | 0.1336 | - |
| convnn-sampled | 0.1334 | - |
| convnn-fast | 0.1279 | - |

Models with pretrained backbones (`none` = the original model):

| model | none | mha | cla |
|---|---|---|---|
| deeplabv3plus | **0.7612** | 0.7472 | **0.7532** |
| fcn8s | 0.7063 | - | - |
| pspnet | 0.7355 | **0.7548** | 0.7499 |
| segnet | 0.6342 | - | - |

## 6. SegFormer

`mha` = SegFormer's reduced (sr ratio) attention; mhla / cla attend everywhere.

### CUB-200-2011

| variant | mha | mhla | cla | kvt | convnn |
|---|---|---|---|---|---|
| segformer-b0 | **0.8547** | 0.8927 | 0.8835 | **0.8989** | **0.8986** |
| segformer-b1 | 0.7476 | 0.9098 | 0.9012 | - | - |
| segformer-b2 | 0.7517 | **0.9163** | **0.9107** | - | - |

### Oxford-IIIT Pet

| variant | mha | mhla | cla | kvt | convnn |
|---|---|---|---|---|---|
| segformer-b0 | **0.8354** | 0.9206 | 0.8991 | **0.9256** | **0.9202** |
| segformer-b1 | 0.7958 | 0.9394 | 0.9175 | - | - |
| segformer-b2 | 0.8212 | **0.9442** | **0.9281** | - | - |

### Pascal VOC 2012 (val)

| variant | mha | mhla | cla | kvt | convnn |
|---|---|---|---|---|---|
| segformer-b0 | **0.1036** | 0.2165 | 0.1575 | **0.1967** | **0.1927** |
| segformer-b1 | 0.0473 | 0.2282 | 0.1725 | - | - |
| segformer-b2 | 0.0528 | **0.2368** | **0.1912** | - | - |

## 7. CLA variants

Every CLA run, grouped by model and placement; options in the attention tag.

### CUB-200-2011

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | peak GiB |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 256 | 0.9517 | 0.9161 | 41.1 | 8.2 | 2.1 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.9516 | 0.9160 | 26.4 | 8.5 | 1.9 |
| pspnet_cla | pspnet | cla | 256 | 0.9480 | 0.9097 | 49.8 | 8.3 | 3.5 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.9470 | 0.9079 | 28.8 | 7.9 | 3.3 |
| segformer_b0_cla | segformer-b0 | cla | 256 | 0.8835 | 0.7998 | 3.2 | 9.3 | 1.2 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 256 | 0.9051 | 0.8363 | 11.8 | 9.7 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 256 | 0.9045 | 0.8354 | 11.8 | 9.1 | 1.8 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 256 | 0.9023 | 0.8316 | 16.4 | 9.7 | 1.8 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 256 | 0.9018 | 0.8307 | 11.8 | 9.7 | 1.9 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.9012 | 0.8296 | 11.8 | 9.2 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 256 | 0.9001 | 0.8278 | 11.8 | 11.3 | 2.2 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 256 | 0.8995 | 0.8268 | 11.8 | 12.1 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 256 | 0.8987 | 0.8254 | 11.8 | 10.1 | 1.9 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 256 | 0.8985 | 0.8252 | 11.8 | 12.0 | 1.9 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 256 | 0.8972 | 0.8229 | 11.8 | 12.7 | 2.0 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.9236 | 0.8679 | 11.8 | 9.8 | 3.5 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.9107 | 0.8459 | 20.4 | 16.8 | 2.9 |
| unet_cla | unet | cla | 256 | 0.9343 | 0.8863 | 43.7 | 4.7 | 4.8 |
| unet_cla_lv3 | unet | cla-lv3 | 256 | 0.9335 | 0.8848 | 47.6 | 7.4 | 6.4 |
| unet_rep_cla_lv1 | unet | rep-cla | 256 | 0.9261 | 0.8722 | 34.2 | 5.6 | 4.8 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 256 | 0.9293 | 0.8777 | 32.7 | 9.5 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 256 | 0.9252 | 0.8706 | 32.7 | 11.5 | 6.6 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 256 | 0.9067 | 0.8389 | 32.7 | 8.9 | 6.3 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 256 | 0.9066 | 0.8388 | 32.7 | 11.0 | 6.4 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 256 | 0.9062 | 0.8382 | 32.7 | 9.3 | 6.3 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.9050 | 0.8360 | 32.7 | 8.9 | 6.3 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 256 | 0.9047 | 0.8355 | 32.7 | 8.9 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 256 | 0.9045 | 0.8352 | 20.0 | 6.3 | 5.3 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 256 | 0.8852 | 0.8027 | 32.3 | 13.1 | 9.3 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 512 | 0.8558 | 0.7526 | 32.3 | 28.9 | 21.8 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 256 | 0.7644 | 0.6025 | 32.2 | 26.6 | 27.0 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 512 | 0.7372 | 0.5581 | 32.2 | 101.4 | 14.5 |

### Oxford-IIIT Pet

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | peak GiB |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 256 | 0.9773 | 0.9703 | 41.1 | 8.3 | 2.1 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.9783 | 0.9715 | 26.4 | 8.4 | 1.9 |
| pspnet_cla | pspnet | cla | 256 | 0.9793 | 0.9728 | 49.8 | 8.3 | 3.5 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.9785 | 0.9718 | 28.8 | 8.1 | 3.3 |
| segformer_b0_cla | segformer-b0 | cla | 256 | 0.8991 | 0.8702 | 3.2 | 9.4 | 1.2 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 256 | 0.9236 | 0.9011 | 11.8 | 9.9 | 1.9 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 256 | 0.9235 | 0.9009 | 16.4 | 9.9 | 1.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 256 | 0.9214 | 0.8984 | 11.8 | 9.8 | 1.8 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 256 | 0.9184 | 0.8945 | 11.8 | 12.6 | 2.0 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 256 | 0.9176 | 0.8936 | 11.8 | 9.8 | 1.9 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.9175 | 0.8935 | 11.8 | 9.3 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 256 | 0.9162 | 0.8917 | 11.8 | 9.3 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 256 | 0.9140 | 0.8890 | 11.8 | 11.6 | 2.2 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 256 | 0.9054 | 0.8784 | 11.8 | 12.1 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 256 | 0.9021 | 0.8746 | 11.8 | 12.1 | 2.1 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.9365 | 0.9174 | 11.8 | 9.9 | 3.5 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.9281 | 0.9067 | 20.4 | 17.0 | 2.9 |
| unet_cla | unet | cla | 256 | 0.9521 | 0.9375 | 43.7 | 4.9 | 4.8 |
| unet_cla_lv3 | unet | cla-lv3 | 256 | 0.9532 | 0.9388 | 47.6 | 7.5 | 6.4 |
| unet_rep_cla_lv1 | unet | rep-cla | 256 | 0.9448 | 0.9281 | 34.2 | 5.8 | 4.8 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 256 | 0.9471 | 0.9310 | 32.7 | 9.5 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 256 | 0.9463 | 0.9301 | 32.7 | 11.5 | 6.6 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 256 | 0.9358 | 0.9165 | 32.7 | 11.2 | 6.4 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.9326 | 0.9124 | 32.7 | 9.0 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 256 | 0.9320 | 0.9116 | 20.0 | 6.3 | 5.3 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 256 | 0.9305 | 0.9098 | 32.7 | 9.1 | 6.3 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 256 | 0.9304 | 0.9096 | 32.7 | 9.2 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 256 | 0.9292 | 0.9082 | 32.7 | 8.8 | 6.3 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 256 | 0.9035 | 0.8757 | 32.3 | 12.8 | 9.3 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 512 | 0.8809 | 0.8468 | 32.3 | 28.9 | 21.8 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 256 | 0.7582 | 0.6973 | 32.2 | 26.7 | 27.0 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 512 | 0.7166 | 0.6498 | 32.2 | 101.4 | 14.5 |

### Pascal VOC 2012 (val)

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | peak GiB |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 256 | 0.7532 | - | 41.2 | 8.5 | 2.2 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.7542 | - | 26.4 | 8.7 | 2.0 |
| pspnet_cla | pspnet | cla | 256 | 0.7499 | - | 49.8 | 8.6 | 3.6 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.7515 | - | 28.8 | 8.3 | 3.4 |
| segformer_b0_cla | segformer-b0 | cla | 256 | 0.1575 | - | 3.3 | 9.7 | 1.3 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 256 | 0.2216 | - | 11.8 | 13.1 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 256 | 0.2155 | - | 11.8 | 10.4 | 2.1 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 256 | 0.1810 | - | 11.8 | 9.6 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 256 | 0.1796 | - | 11.8 | 12.3 | 2.2 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 256 | 0.1788 | - | 11.8 | 12.3 | 2.1 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 256 | 0.1745 | - | 11.8 | 10.2 | 2.0 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 256 | 0.1731 | - | 11.8 | 10.2 | 2.0 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.1725 | - | 11.8 | 9.4 | 2.0 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 256 | 0.1660 | - | 16.4 | 10.2 | 1.9 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 256 | 0.1608 | - | 11.8 | 11.8 | 2.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.2008 | - | 11.8 | 9.9 | 3.8 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.1912 | - | 20.4 | 16.9 | 3.0 |
| unet_cla | unet | cla | 256 | 0.1564 | - | 43.7 | 5.1 | 4.8 |
| unet_cla_lv3 | unet | cla-lv3 | 256 | 0.1984 | - | 47.6 | 7.7 | 6.4 |
| unet_rep_cla_lv1 | unet | rep-cla | 256 | 0.1478 | - | 34.2 | 5.9 | 4.9 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 256 | 0.1746 | - | 20.0 | 6.4 | 5.3 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 256 | 0.1638 | - | 32.7 | 9.7 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 256 | 0.1502 | - | 32.7 | 11.9 | 6.6 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 256 | 0.1441 | - | 32.7 | 9.2 | 6.4 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 256 | 0.1330 | - | 32.7 | 9.6 | 6.4 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.1291 | - | 32.7 | 9.1 | 6.4 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 256 | 0.1274 | - | 32.7 | 9.1 | 6.4 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 256 | 0.1261 | - | 32.7 | 11.4 | 6.5 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 256 | 0.1672 | - | 32.3 | 12.7 | 9.4 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 512 | 0.1244 | - | 32.3 | 29.3 | 21.9 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 256 | 0.0920 | - | 32.2 | 26.8 | 27.0 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 512 | 0.0851 | - | 32.2 | 101.6 | 14.6 |

## 8. Image size

Runs at other sizes next to the 256 px run of the same model and attention (matched by model and attention tag).

| dataset | model | attention | px | mIoU | ms/img | peak GiB | train h |
|---|---|---|---|---|---|---|---|
| cub | segformer-b1 | cla | 256 -> 512 | 0.9012 -> 0.9236 | 9.2 -> 9.8 | 1.8 -> 3.5 | 0.23 -> 0.58 |
| cub | segformer-b1 | mha | 256 -> 512 | 0.7476 -> 0.7642 | 7.3 -> 7.3 | 1.6 -> 2.9 | 0.19 -> 0.49 |
| cub | segformer-b1 | mhla | 256 -> 512 | 0.9098 -> 0.9282 | 8.8 -> 9.1 | 1.8 -> 3.4 | 0.22 -> 0.56 |
| cub | unet | none | 256 -> 512 | 0.9265 -> 0.9052 | 3.9 -> 9.0 | 4.4 -> 12.1 | 0.35 -> 1.34 |
| cub | unet | rep-cla-lv3 | 256 -> 512 | 0.8852 -> 0.8558 | 13.1 -> 28.9 | 9.3 -> 21.8 | 0.66 -> 2.46 |
| cub | unet | rep-cla-lv5 | 256 -> 512 | 0.7644 -> 0.7372 | 26.6 -> 101.4 | 27.0 -> 14.5 | 1.79 -> 10.87 |
| cub | unet | rep-mha-lv3 | 256 -> 512 | 0.8982 -> 0.8843 | 10.4 -> 71.3 | 7.7 -> 18.5 | 0.67 -> 3.89 |
| pets | segformer-b1 | cla | 256 -> 512 | 0.9175 -> 0.9365 | 9.3 -> 9.9 | 1.8 -> 3.5 | 0.23 -> 0.57 |
| pets | segformer-b1 | mha | 256 -> 512 | 0.7958 -> 0.6326 | 7.3 -> 7.4 | 1.6 -> 2.9 | 0.19 -> 0.49 |
| pets | segformer-b1 | mhla | 256 -> 512 | 0.9394 -> 0.9449 | 8.8 -> 9.3 | 1.8 -> 3.4 | 0.22 -> 0.55 |
| pets | unet | none | 256 -> 512 | 0.9426 -> 0.9237 | 4.0 -> 9.4 | 4.4 -> 12.1 | 0.34 -> 1.32 |
| pets | unet | rep-cla-lv3 | 256 -> 512 | 0.9035 -> 0.8809 | 12.8 -> 28.9 | 9.3 -> 21.8 | 0.64 -> 2.43 |
| pets | unet | rep-cla-lv5 | 256 -> 512 | 0.7582 -> 0.7166 | 26.7 -> 101.4 | 27.0 -> 14.5 | 1.76 -> 10.69 |
| pets | unet | rep-mha-lv3 | 256 -> 512 | 0.9081 -> 0.9099 | 10.4 -> 71.4 | 7.7 -> 18.5 | 0.66 -> 3.83 |
| voc | segformer-b1 | cla | 256 -> 512 | 0.1725 -> 0.2008 | 9.4 -> 9.9 | 2.0 -> 3.8 | 0.12 -> 0.30 |
| voc | segformer-b1 | mha | 256 -> 512 | 0.0473 -> 0.0372 | 7.3 -> 7.6 | 1.7 -> 3.2 | 0.10 -> 0.30 |
| voc | segformer-b1 | mhla | 256 -> 512 | 0.2282 -> 0.2815 | 9.1 -> 9.5 | 2.0 -> 3.7 | 0.11 -> 0.29 |
| voc | unet | none | 256 -> 512 | 0.1543 -> 0.1110 | 4.1 -> 9.6 | 4.5 -> 12.1 | 0.18 -> 0.67 |
| voc | unet | rep-cla-lv3 | 256 -> 512 | 0.1672 -> 0.1244 | 12.7 -> 29.3 | 9.4 -> 21.9 | 0.33 -> 1.22 |
| voc | unet | rep-cla-lv5 | 256 -> 512 | 0.0920 -> 0.0851 | 26.8 -> 101.6 | 27.0 -> 14.6 | 0.88 -> 5.32 |
| voc | unet | rep-mha-lv3 | 256 -> 512 | 0.1591 -> 0.1083 | 10.7 -> 71.6 | 7.7 -> 18.6 | 0.34 -> 1.91 |

## 9. Pascal VOC per-class IoU (%)

| config | mIoU | background | aeroplane | bicycle | bird | boat | bottle | bus | car | cat | chair | cow | diningtable | dog | horse | motorbike | person | pottedplant | sheep | sofa | train | tvmonitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | **0.7612** | 94.2 | 88.6 | 63.2 | 88.3 | **77.5** | 76.8 | 89.2 | 84.5 | 89.0 | 34.8 | 82.7 | 57.0 | 83.2 | 81.7 | 79.6 | 83.2 | 55.6 | 85.4 | 46.6 | 85.5 | 72.0 |
| deeplabv3plus_rep_mha | 0.7549 | 94.2 | 88.5 | 63.1 | 88.8 | 76.1 | 72.9 | 91.0 | 85.5 | 89.9 | 33.0 | 80.4 | **59.8** | 83.7 | 76.9 | 79.7 | **83.6** | 55.3 | 81.3 | 44.6 | 86.8 | 70.2 |
| pspnet_mha | 0.7548 | **94.2** | 87.7 | 59.4 | **89.1** | 76.4 | 75.7 | 90.6 | 85.8 | 88.3 | 32.2 | 77.7 | 56.6 | 81.2 | 77.2 | 81.1 | 83.0 | **58.0** | 84.3 | 44.2 | **87.3** | 75.4 |
| deeplabv3plus_rep_cla | 0.7542 | 94.1 | 88.6 | 62.9 | 86.2 | 73.2 | 75.8 | 89.4 | **86.5** | 89.1 | **34.8** | 80.9 | 57.1 | 82.6 | 75.2 | 79.1 | 83.0 | 53.5 | **85.8** | **47.7** | 85.4 | 72.7 |
| deeplabv3plus_cla | 0.7532 | 93.9 | 88.3 | 62.5 | 85.9 | 75.7 | 77.2 | 86.7 | 84.9 | 86.9 | 33.3 | 84.1 | 56.9 | 80.5 | 76.8 | **81.2** | 82.0 | 56.8 | 84.7 | 47.4 | 81.8 | 74.4 |
| deeplabv3plus_rep_convnn | 0.7524 | 94.0 | **89.5** | **63.5** | 88.4 | 73.3 | **77.3** | 90.7 | 84.8 | 88.1 | 34.0 | 80.3 | 57.8 | 82.1 | 74.1 | 79.2 | 82.9 | 54.1 | 82.8 | 42.9 | 85.4 | 74.6 |
| pspnet_rep_mha | 0.7521 | 94.1 | 89.3 | 56.1 | 88.0 | 74.6 | 77.1 | 90.7 | 84.7 | **90.8** | 29.2 | 82.0 | 56.3 | **83.9** | 81.4 | 79.8 | 83.4 | 56.5 | 81.7 | 40.6 | 83.8 | 75.3 |
| pspnet_rep_cla | 0.7515 | 94.0 | 88.4 | 58.4 | 87.5 | 73.7 | 74.8 | 90.3 | 83.3 | 89.9 | 31.6 | **85.3** | 57.0 | 83.1 | **81.9** | 80.0 | 82.8 | 51.3 | 80.9 | 44.7 | 85.4 | 74.0 |
| pspnet_cla | 0.7499 | 94.0 | 87.6 | 59.4 | 87.3 | 73.9 | 72.8 | **91.0** | 85.6 | 87.7 | 29.7 | 82.3 | 57.6 | 80.6 | 78.1 | 79.6 | 82.8 | 56.4 | 84.8 | 41.0 | 87.1 | 75.3 |
| deeplabv3plus_mha | 0.7472 | 94.0 | 88.8 | 63.2 | 85.8 | 74.5 | 76.9 | 86.3 | 84.7 | 87.6 | 34.1 | 77.0 | 57.0 | 80.9 | 75.1 | 80.6 | 82.4 | 57.1 | 83.6 | 44.7 | 82.7 | 72.3 |
| pspnet | 0.7355 | 93.8 | 86.9 | 57.0 | 87.0 | 72.9 | 71.7 | 89.8 | 84.6 | 86.0 | 31.0 | 77.3 | 54.2 | 78.3 | 77.5 | 78.9 | 82.4 | 54.0 | 79.6 | 40.2 | 85.4 | **76.2** |
| fcn8s | 0.7063 | 93.0 | 84.6 | 57.8 | 83.5 | 69.0 | 72.2 | 85.8 | 82.2 | 83.8 | 26.4 | 74.5 | 52.4 | 76.2 | 72.5 | 75.2 | 80.5 | 43.6 | 79.9 | 41.0 | 79.6 | 69.5 |
| deeplabv3plus_rep_none | 0.6915 | 93.2 | 86.1 | 57.7 | 80.2 | 68.8 | 68.2 | 80.8 | 78.6 | 82.5 | 26.6 | 73.4 | 49.1 | 75.4 | 71.3 | 71.5 | 81.8 | 47.0 | 74.9 | 39.7 | 76.5 | 69.2 |
| pspnet_rep_none | 0.6767 | 92.8 | 84.3 | 51.7 | 79.4 | 67.5 | 68.6 | 82.5 | 79.3 | 81.0 | 26.7 | 69.8 | 44.8 | 73.4 | 67.3 | 69.7 | 80.7 | 45.1 | 73.0 | 39.9 | 76.8 | 66.9 |
| segnet | 0.6342 | 92.5 | 82.2 | 52.0 | 71.4 | 61.4 | 59.5 | 78.6 | 77.1 | 77.5 | 19.8 | 64.4 | 47.4 | 70.3 | 57.0 | 70.6 | 78.6 | 41.1 | 64.0 | 34.9 | 69.0 | 62.4 |
| segformer_b1_mhla_512 | 0.2815 | 83.0 | 44.9 | 20.4 | 26.3 | 28.8 | 10.3 | 46.1 | 36.8 | 31.0 | 7.8 | 23.5 | 17.4 | 20.8 | 19.5 | 32.7 | 48.4 | 8.2 | 22.3 | 8.6 | 40.4 | 14.0 |
| segformer_b2_mhla | 0.2368 | 81.3 | 36.0 | 12.1 | 16.8 | 18.2 | 9.4 | 38.5 | 30.7 | 25.1 | 3.7 | 19.9 | 16.9 | 15.6 | 16.8 | 22.9 | 42.0 | 8.2 | 21.5 | 6.3 | 34.5 | 21.0 |
| segformer_b1_mhla | 0.2282 | 81.1 | 34.8 | 13.9 | 17.9 | 17.1 | 5.3 | 35.7 | 32.1 | 24.6 | 4.6 | 13.6 | 19.0 | 14.8 | 15.3 | 26.6 | 42.4 | 5.9 | 16.6 | 5.8 | 32.1 | 19.9 |
| segformer_b1_cla_blk2_loc3 | 0.2216 | 80.7 | 37.5 | 10.3 | 13.8 | 17.7 | 7.8 | 32.7 | 28.0 | 21.5 | 2.2 | 18.6 | 14.3 | 16.7 | 17.8 | 22.3 | 40.0 | 9.1 | 20.8 | 5.8 | 29.5 | 18.3 |
| segformer_b0_mhla | 0.2165 | 80.0 | 37.8 | 9.5 | 11.1 | 16.1 | 5.9 | 34.1 | 31.0 | 22.4 | 3.0 | 17.5 | 15.3 | 14.8 | 16.4 | 23.5 | 39.6 | 2.5 | 19.5 | 5.0 | 30.7 | 19.1 |
| segformer_b1_cla_loc3 | 0.2155 | 80.9 | 32.7 | 5.0 | 13.4 | 18.0 | 6.2 | 33.7 | 30.9 | 21.7 | 4.3 | 16.3 | 16.5 | 13.7 | 19.3 | 20.8 | 39.8 | 7.0 | 18.5 | 7.3 | 30.4 | 16.1 |
| unet_mhla_lv3 | 0.2048 | 82.4 | 29.2 | 0.0 | 14.3 | 3.6 | 1.1 | 47.8 | 34.1 | 33.7 | 0.3 | 10.9 | 6.0 | 19.0 | 17.9 | 27.1 | 40.4 | 2.0 | 19.0 | 5.7 | 33.5 | 1.9 |
| segformer_b1_cla_512 | 0.2008 | 79.1 | 37.0 | 11.8 | 12.9 | 15.4 | 4.0 | 34.9 | 20.9 | 24.0 | 2.1 | 16.3 | 10.6 | 14.6 | 14.2 | 21.4 | 36.3 | 4.8 | 14.0 | 5.2 | 29.9 | 12.0 |
| unet_cla_lv3 | 0.1984 | 82.5 | 33.1 | 0.0 | 10.7 | 6.4 | 1.2 | 47.4 | 34.9 | 36.1 | 0.1 | 5.5 | 3.2 | 18.9 | 17.6 | 24.5 | 41.4 | 1.5 | 17.7 | 4.5 | 26.8 | 2.6 |
| segformer_b0_kvt | 0.1967 | 78.8 | 31.4 | 3.4 | 9.5 | 14.6 | 6.8 | 28.3 | 32.3 | 21.7 | 2.6 | 13.6 | 15.2 | 13.7 | 11.1 | 24.5 | 38.7 | 6.9 | 15.6 | 2.8 | 25.6 | 16.0 |
| segformer_b0_convnn | 0.1927 | 78.8 | 29.3 | 4.2 | 10.8 | 15.4 | 6.8 | 32.3 | 25.9 | 19.8 | 2.8 | 12.7 | 12.6 | 15.5 | 9.7 | 24.4 | 37.8 | 5.1 | 19.9 | 2.4 | 29.5 | 9.0 |
| segformer_b2_cla | 0.1912 | 79.4 | 27.7 | 8.9 | 12.5 | 12.9 | 5.8 | 26.8 | 23.0 | 16.9 | 2.0 | 21.8 | 14.3 | 13.1 | 15.8 | 22.5 | 37.4 | 5.7 | 13.2 | 4.4 | 21.5 | 15.7 |
| unet_mha_lv3 | 0.1843 | 82.1 | 32.9 | 0.0 | 1.3 | 5.3 | 0.1 | 40.3 | 29.9 | 34.2 | 1.4 | 6.2 | 2.8 | 16.6 | 16.4 | 26.5 | 40.4 | 1.1 | 20.0 | 5.9 | 22.4 | 1.3 |
| segformer_b1_cla_relu | 0.1810 | 78.6 | 26.9 | 2.7 | 11.0 | 15.8 | 6.0 | 22.9 | 18.2 | 20.5 | 1.4 | 21.2 | 12.3 | 11.6 | 12.7 | 20.9 | 35.6 | 2.6 | 15.7 | 5.6 | 22.4 | 15.8 |
| segformer_b1_cla_blk4 | 0.1796 | 78.9 | 26.1 | 7.9 | 14.0 | 13.2 | 3.5 | 24.9 | 19.3 | 17.8 | 1.1 | 17.4 | 11.4 | 11.6 | 12.1 | 19.4 | 33.3 | 2.7 | 18.7 | 2.7 | 27.2 | 14.0 |
| segformer_b1_cla_blk2 | 0.1788 | 79.0 | 28.5 | 5.4 | 10.1 | 14.8 | 1.9 | 27.6 | 19.2 | 18.1 | 1.4 | 17.0 | 7.3 | 10.3 | 14.7 | 18.5 | 35.2 | 6.9 | 15.0 | 4.2 | 25.2 | 15.2 |
| unet_rep_cla_lv2_d1 | 0.1746 | 81.3 | 30.2 | 0.0 | 0.5 | 8.0 | 0.0 | 33.9 | 33.9 | 31.0 | 0.0 | 2.0 | 0.6 | 13.5 | 14.9 | 24.3 | 39.8 | 1.4 | 21.3 | 0.0 | 27.8 | 2.2 |
| segformer_b1_cla_convbackend | 0.1745 | 78.3 | 27.1 | 5.4 | 10.8 | 17.6 | 3.5 | 27.8 | 17.5 | 18.9 | 1.8 | 12.4 | 7.4 | 10.3 | 11.7 | 19.0 | 33.8 | 3.2 | 19.2 | 4.4 | 22.5 | 13.9 |
| unet_rep_mhla_lv3 | 0.1740 | 78.9 | 34.6 | 0.0 | 15.3 | 4.6 | 0.1 | 31.1 | 25.6 | 29.6 | 0.0 | 10.2 | 1.4 | 13.1 | 11.6 | 25.9 | 35.9 | 2.7 | 22.7 | 0.0 | 19.9 | 2.3 |
| segformer_b1_cla_softmax | 0.1731 | 78.7 | 30.8 | 3.7 | 14.3 | 16.9 | 3.2 | 24.8 | 19.1 | 19.0 | 1.1 | 14.2 | 8.5 | 10.3 | 10.7 | 18.9 | 35.3 | 1.9 | 14.8 | 5.1 | 23.3 | 9.0 |
| unet_mhla | 0.1730 | 82.6 | 27.0 | 0.0 | 0.0 | 2.2 | 0.0 | 38.8 | 35.4 | 34.8 | 0.0 | 9.0 | 0.1 | 11.9 | 16.7 | 24.8 | 41.4 | 1.0 | 16.1 | 0.2 | 20.2 | 1.0 |
| segformer_b1_cla | 0.1725 | 78.2 | 31.0 | 5.7 | 10.0 | 12.2 | 4.8 | 25.6 | 19.0 | 19.0 | 2.1 | 10.1 | 9.7 | 12.0 | 12.3 | 17.7 | 35.7 | 1.0 | 12.0 | 7.0 | 21.2 | 16.2 |
| unet_rep_none_lv1 | 0.1694 | 83.0 | 14.3 | 0.0 | 2.0 | 4.3 | 0.0 | 34.2 | 30.7 | 29.0 | 0.6 | 6.8 | 4.6 | 12.6 | 13.4 | 27.7 | 44.8 | 1.1 | 25.7 | 1.1 | 19.8 | 0.0 |
| unet_rep_cla_lv3 | 0.1672 | 79.1 | 29.2 | 0.0 | 8.1 | 6.9 | 0.2 | 33.1 | 27.2 | 27.6 | 0.0 | 13.7 | 1.0 | 11.9 | 8.1 | 24.0 | 34.7 | 0.3 | 22.8 | 0.0 | 19.5 | 3.8 |
| segformer_b1_cla_kv2 | 0.1660 | 78.3 | 26.7 | 4.3 | 12.5 | 11.5 | 3.8 | 25.1 | 19.0 | 18.3 | 0.7 | 16.2 | 4.0 | 11.0 | 12.9 | 18.8 | 32.7 | 3.5 | 14.4 | 1.1 | 20.2 | 13.8 |
| unet_rep_cla_lv2_loc3 | 0.1638 | 81.1 | 30.7 | 0.0 | 0.1 | 10.2 | 0.1 | 31.8 | 32.4 | 30.2 | 0.0 | 4.7 | 0.8 | 11.7 | 15.6 | 20.5 | 36.2 | 1.0 | 15.0 | 0.1 | 18.9 | 2.8 |
| segformer_b1_cla_focused | 0.1608 | 78.5 | 28.9 | 3.5 | 10.9 | 16.6 | 2.8 | 24.5 | 18.0 | 19.4 | 1.1 | 8.4 | 9.9 | 11.1 | 9.6 | 17.6 | 34.6 | 1.2 | 14.7 | 2.4 | 18.4 | 5.7 |
| unet_rep_mha_lv3 | 0.1591 | 78.9 | 31.9 | 0.0 | 1.3 | 7.5 | 0.1 | 29.0 | 28.8 | 28.4 | 0.0 | 12.5 | 1.1 | 12.5 | 7.6 | 19.9 | 34.8 | 1.9 | 21.1 | 0.0 | 15.7 | 1.1 |
| segformer_b0_cla | 0.1575 | 78.3 | 24.4 | 1.5 | 8.7 | 13.8 | 4.3 | 24.4 | 17.7 | 18.0 | 0.1 | 10.3 | 7.8 | 13.7 | 9.6 | 15.4 | 31.7 | 1.0 | 17.4 | 1.3 | 18.9 | 12.3 |
| unet_cla | 0.1564 | 82.3 | 20.4 | 0.0 | 0.0 | 0.0 | 0.0 | 34.4 | 30.2 | 32.5 | 0.0 | 2.0 | 0.9 | 11.4 | 15.2 | 18.3 | 41.5 | 0.3 | 17.7 | 0.0 | 21.3 | 0.0 |
| unet | 0.1543 | 83.7 | 8.2 | 0.0 | 1.4 | 0.9 | 0.0 | 36.8 | 36.0 | 28.2 | 0.0 | 0.7 | 0.7 | 13.3 | 11.8 | 26.1 | 46.5 | 1.7 | 10.4 | 0.9 | 16.7 | 0.0 |
| unet_rep_cla_lv2_blk2_loc3 | 0.1502 | 82.0 | 21.8 | 0.0 | 0.6 | 0.0 | 0.0 | 29.3 | 30.7 | 29.9 | 0.0 | 1.6 | 0.1 | 11.6 | 15.7 | 23.3 | 38.6 | 0.3 | 12.9 | 0.0 | 16.3 | 0.8 |
| unet_rep_cla_lv1 | 0.1478 | 82.0 | 9.4 | 0.0 | 0.4 | 0.3 | 0.0 | 29.6 | 25.9 | 32.7 | 0.0 | 1.0 | 0.6 | 13.4 | 8.7 | 24.1 | 40.3 | 1.4 | 16.2 | 0.0 | 24.2 | 0.0 |
| unet_rep_cla_lv2_relu | 0.1441 | 81.1 | 7.9 | 0.0 | 0.4 | 0.4 | 0.0 | 27.1 | 27.3 | 32.0 | 0.5 | 1.5 | 0.2 | 14.6 | 7.0 | 21.9 | 37.9 | 1.7 | 19.3 | 0.4 | 21.0 | 0.4 |
| unet_kvt | 0.1426 | 81.0 | 28.2 | 0.0 | 0.2 | 6.8 | 0.0 | 28.1 | 26.1 | 29.9 | 0.0 | 0.3 | 0.1 | 6.3 | 10.8 | 17.3 | 35.1 | 0.3 | 5.0 | 0.1 | 24.0 | 0.1 |
| unet_rep_mhla_lv1 | 0.1365 | 81.6 | 3.4 | 0.0 | 0.6 | 0.0 | 0.0 | 28.2 | 29.8 | 30.7 | 0.0 | 1.4 | 0.4 | 11.4 | 7.5 | 22.3 | 39.1 | 0.9 | 11.7 | 0.0 | 17.6 | 0.0 |
| unet_rep_kvt_lv2 | 0.1353 | 80.0 | 13.6 | 0.0 | 0.2 | 1.0 | 0.0 | 33.1 | 29.3 | 26.8 | 0.0 | 0.1 | 0.4 | 12.7 | 5.3 | 16.4 | 32.9 | 0.1 | 14.3 | 0.0 | 17.9 | 0.0 |
| unet_rep_mhla_lv2 | 0.1344 | 80.7 | 2.4 | 0.0 | 0.1 | 0.2 | 0.0 | 26.5 | 23.0 | 29.9 | 0.0 | 1.5 | 0.0 | 10.2 | 9.8 | 18.9 | 34.9 | 0.8 | 20.1 | 0.2 | 22.6 | 0.5 |
| unet_convnn | 0.1336 | 81.7 | 14.2 | 0.0 | 0.1 | 0.0 | 0.2 | 19.1 | 28.2 | 28.5 | 0.0 | 1.3 | 0.3 | 8.3 | 14.3 | 16.3 | 39.4 | 0.4 | 7.9 | 0.4 | 19.1 | 1.1 |
| unet_rep_none_lv2 | 0.1336 | 81.5 | 11.2 | 0.0 | 0.9 | 0.2 | 0.0 | 22.7 | 19.6 | 26.4 | 1.5 | 4.8 | 0.6 | 6.9 | 8.8 | 22.3 | 37.2 | 1.4 | 18.9 | 1.5 | 13.0 | 1.2 |
| unet_convnn_sampled | 0.1334 | 81.3 | 24.5 | 0.0 | 0.1 | 2.0 | 0.0 | 27.5 | 27.3 | 27.4 | 0.0 | 0.3 | 0.0 | 9.7 | 6.6 | 15.8 | 37.8 | 0.2 | 1.0 | 0.0 | 16.6 | 2.0 |
| unet_rep_cla_lv2_softmax | 0.1330 | 81.1 | 1.9 | 0.0 | 0.6 | 0.1 | 0.0 | 23.7 | 22.5 | 32.7 | 0.0 | 1.8 | 0.1 | 14.4 | 5.8 | 19.4 | 35.6 | 1.3 | 15.6 | 0.0 | 22.0 | 0.8 |
| unet_rep_cla_lv2 | 0.1291 | 80.4 | 4.0 | 0.0 | 0.5 | 0.5 | 0.0 | 25.0 | 23.9 | 28.3 | 0.0 | 1.0 | 0.0 | 9.6 | 5.7 | 18.8 | 37.7 | 0.9 | 13.4 | 0.0 | 21.1 | 0.3 |
| unet_convnn_fast | 0.1279 | 82.1 | 4.1 | 0.0 | 0.2 | 1.3 | 0.0 | 29.4 | 30.9 | 28.7 | 0.0 | 0.7 | 0.1 | 8.7 | 9.0 | 17.7 | 39.5 | 0.4 | 2.2 | 0.0 | 13.6 | 0.0 |
| unet_rep_cla_lv2_hd32 | 0.1274 | 80.6 | 3.1 | 0.0 | 0.2 | 0.8 | 0.0 | 28.2 | 24.8 | 28.3 | 0.0 | 0.1 | 0.0 | 11.0 | 3.4 | 18.2 | 35.2 | 1.0 | 12.1 | 0.0 | 19.8 | 0.6 |
| unet_rep_cla_lv2_blk2 | 0.1261 | 80.7 | 4.2 | 0.0 | 0.1 | 0.1 | 0.0 | 25.7 | 22.2 | 25.6 | 0.7 | 0.3 | 0.0 | 12.2 | 3.1 | 18.5 | 33.3 | 1.6 | 16.8 | 0.0 | 19.0 | 0.5 |
| unet_rep_cla_lv3_512 | 0.1244 | 76.5 | 22.5 | 0.0 | 6.4 | 2.8 | 0.0 | 22.1 | 14.1 | 21.7 | 0.0 | 8.6 | 0.0 | 3.8 | 8.0 | 13.7 | 29.3 | 1.5 | 19.9 | 0.0 | 9.2 | 1.0 |
| unet_mha | 0.1235 | 81.3 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 26.3 | 34.5 | 27.3 | 0.0 | 0.0 | 0.0 | 11.6 | 5.4 | 16.6 | 37.3 | 0.1 | 0.1 | 0.0 | 17.4 | 0.0 |
| unet_rep_mha_lv2 | 0.1224 | 79.6 | 21.8 | 0.0 | 0.4 | 2.1 | 0.0 | 28.7 | 20.3 | 25.9 | 0.0 | 1.0 | 0.0 | 6.2 | 0.4 | 19.6 | 29.8 | 1.4 | 12.5 | 0.0 | 6.9 | 0.5 |
| unet_rep_mha_lv1 | 0.1172 | 79.6 | 3.0 | 0.0 | 1.2 | 0.0 | 0.0 | 22.2 | 25.5 | 25.2 | 0.0 | 0.1 | 0.0 | 8.4 | 1.4 | 17.4 | 33.8 | 1.1 | 16.1 | 0.0 | 11.1 | 0.0 |
| unet_512 | 0.1110 | 82.1 | 1.2 | 0.0 | 0.1 | 0.0 | 0.0 | 27.5 | 25.8 | 26.6 | 0.0 | 0.0 | 0.0 | 7.1 | 2.5 | 17.0 | 36.2 | 1.0 | 0.8 | 0.0 | 5.1 | 0.0 |
| unet_rep_mha_lv3_512 | 0.1083 | 76.0 | 18.1 | 0.0 | 1.0 | 1.3 | 0.0 | 18.0 | 12.3 | 20.3 | 0.0 | 6.6 | 0.0 | 4.9 | 9.8 | 17.5 | 28.6 | 0.8 | 8.6 | 0.0 | 3.5 | 0.0 |
| unet_rep_convnn_sampled_lv1 | 0.1053 | 78.7 | 4.7 | 0.0 | 0.1 | 0.0 | 0.0 | 15.4 | 18.9 | 23.5 | 0.0 | 0.1 | 0.0 | 5.9 | 1.4 | 13.9 | 31.5 | 0.7 | 16.6 | 0.0 | 9.5 | 0.1 |
| segformer_b0_mha | 0.1036 | 76.5 | 15.8 | 0.0 | 4.7 | 6.7 | 0.0 | 14.7 | 8.9 | 11.8 | 0.0 | 8.1 | 4.7 | 5.5 | 5.7 | 8.9 | 25.3 | 0.2 | 4.4 | 3.3 | 10.4 | 1.9 |
| unet_rep_convnn_lv2 | 0.1020 | 79.6 | 1.9 | 0.0 | 0.2 | 0.0 | 0.0 | 22.7 | 19.5 | 25.3 | 0.0 | 0.1 | 0.1 | 8.0 | 1.7 | 13.3 | 29.7 | 0.9 | 3.8 | 0.0 | 7.6 | 0.0 |
| unet_rep_kvt_lv1 | 0.1020 | 79.5 | 4.8 | 0.0 | 0.0 | 0.0 | 0.0 | 15.3 | 23.5 | 24.4 | 0.0 | 0.1 | 0.0 | 11.0 | 2.2 | 17.0 | 28.2 | 0.2 | 0.7 | 0.0 | 7.2 | 0.0 |
| unet_rep_mhla_lv5 | 0.1006 | 73.6 | 17.7 | 0.0 | 3.8 | 3.5 | 3.1 | 9.2 | 5.8 | 11.5 | 0.0 | 9.9 | 4.8 | 5.9 | 7.5 | 7.5 | 21.5 | 2.1 | 5.7 | 0.8 | 10.4 | 7.0 |
| unet_rep_convnn_lv1 | 0.0947 | 78.5 | 4.0 | 0.0 | 0.0 | 0.0 | 0.0 | 13.8 | 19.4 | 23.6 | 0.0 | 0.0 | 0.0 | 3.7 | 0.5 | 12.7 | 29.1 | 0.1 | 3.6 | 0.0 | 9.3 | 0.6 |
| unet_rep_cla_lv5 | 0.0920 | 73.2 | 19.9 | 0.0 | 1.6 | 4.3 | 2.3 | 7.0 | 4.9 | 10.6 | 0.0 | 12.9 | 0.6 | 1.3 | 4.7 | 6.8 | 23.2 | 1.3 | 5.0 | 0.8 | 10.3 | 2.5 |
| unet_rep_cla_lv5_512 | 0.0851 | 73.5 | 16.4 | 0.0 | 1.6 | 2.1 | 0.9 | 4.0 | 3.1 | 5.0 | 0.0 | 11.5 | 6.1 | 1.7 | 7.4 | 6.5 | 18.2 | 4.2 | 5.8 | 0.5 | 7.6 | 2.6 |
| unet_rep_none_lv3 | 0.0767 | 77.5 | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 | 9.4 | 5.8 | 20.7 | 0.0 | 0.0 | 0.0 | 0.9 | 0.8 | 8.4 | 24.2 | 0.4 | 8.0 | 0.0 | 0.8 | 0.0 |
| segformer_b2_mha | 0.0528 | 74.7 | 6.3 | 0.0 | 0.4 | 0.5 | 0.0 | 1.1 | 1.0 | 4.1 | 0.0 | 0.0 | 0.0 | 0.6 | 1.7 | 1.0 | 14.6 | 0.0 | 1.8 | 0.1 | 3.1 | 0.0 |
| segformer_b1_mha | 0.0473 | 74.2 | 4.2 | 0.0 | 0.5 | 0.0 | 0.0 | 1.2 | 1.0 | 3.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 | 12.7 | 0.0 | 0.0 | 0.0 | 1.4 | 0.2 |
| unet_rep_none_lv5 | 0.0403 | 73.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 9.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| segformer_b1_mha_512 | 0.0372 | 73.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 10. Failed runs

```
2026-12-15 16:57:59  02_conv_replace pets unet_rep_cla_lv5: training
2026-12-18 07:27:23  06_resolution cub unet_rep_cla_lv5_512: training
2026-12-18 17:07:27  06_resolution pets unet_rep_cla_lv5_512: training
2026-12-18 23:00:53  06_resolution voc unet_rep_cla_lv5_512: training
```

## 11. Visualizations

Columns: test images. Rows: image, prediction, ground truth.

### CUB-200-2011

**deeplabv3plus_rep_convnn**: deeplabv3plus [rep-convnn-k9-depthwise], mIoU 0.9521

![deeplabv3plus_rep_convnn](../cub/deeplabv3plus_rep_convnn/vis_test.png)

**deeplabv3plus_rep_mha**: deeplabv3plus [rep-mha], mIoU 0.9521

![deeplabv3plus_rep_mha](../cub/deeplabv3plus_rep_mha/vis_test.png)

**deeplabv3plus_rep_none**: deeplabv3plus [rep-none], mIoU 0.9518

![deeplabv3plus_rep_none](../cub/deeplabv3plus_rep_none/vis_test.png)

**deeplabv3plus_cla**: deeplabv3plus [cla], mIoU 0.9517

![deeplabv3plus_cla](../cub/deeplabv3plus_cla/vis_test.png)

**deeplabv3plus**: deeplabv3plus [none], mIoU 0.9517

![deeplabv3plus](../cub/deeplabv3plus/vis_test.png)

**deeplabv3plus_rep_cla**: deeplabv3plus [rep-cla], mIoU 0.9516

![deeplabv3plus_rep_cla](../cub/deeplabv3plus_rep_cla/vis_test.png)

**deeplabv3plus_mha**: deeplabv3plus [mha], mIoU 0.9516

![deeplabv3plus_mha](../cub/deeplabv3plus_mha/vis_test.png)

**segnet**: segnet [none], mIoU 0.9514

![segnet](../cub/segnet/vis_test.png)

**pspnet_mha**: pspnet [mha], mIoU 0.9482

![pspnet_mha](../cub/pspnet_mha/vis_test.png)

**pspnet_cla**: pspnet [cla], mIoU 0.9480

![pspnet_cla](../cub/pspnet_cla/vis_test.png)

**pspnet**: pspnet [none], mIoU 0.9475

![pspnet](../cub/pspnet/vis_test.png)

**pspnet_rep_mha**: pspnet [rep-mha], mIoU 0.9473

![pspnet_rep_mha](../cub/pspnet_rep_mha/vis_test.png)

**pspnet_rep_cla**: pspnet [rep-cla], mIoU 0.9470

![pspnet_rep_cla](../cub/pspnet_rep_cla/vis_test.png)

**pspnet_rep_none**: pspnet [rep-none], mIoU 0.9468

![pspnet_rep_none](../cub/pspnet_rep_none/vis_test.png)

**fcn8s**: fcn8s [none], mIoU 0.9428

![fcn8s](../cub/fcn8s/vis_test.png)

**unet_cla**: unet [cla], mIoU 0.9343

![unet_cla](../cub/unet_cla/vis_test.png)

**unet_mhla**: unet [mhla], mIoU 0.9340

![unet_mhla](../cub/unet_mhla/vis_test.png)

**unet_mhla_lv3**: unet [mhla-lv3], mIoU 0.9335

![unet_mhla_lv3](../cub/unet_mhla_lv3/vis_test.png)

**unet_cla_lv3**: unet [cla-lv3], mIoU 0.9335

![unet_cla_lv3](../cub/unet_cla_lv3/vis_test.png)

**unet_rep_cla_lv2_loc3**: unet [rep-cla-loc3-lv2], mIoU 0.9293

![unet_rep_cla_lv2_loc3](../cub/unet_rep_cla_lv2_loc3/vis_test.png)

**unet_mha_lv3**: unet [mha-lv3], mIoU 0.9288

![unet_mha_lv3](../cub/unet_mha_lv3/vis_test.png)

**unet_kvt**: unet [kvt-top64], mIoU 0.9283

![unet_kvt](../cub/unet_kvt/vis_test.png)

**segformer_b1_mhla_512**: segformer-b1 [mhla], mIoU 0.9282

![segformer_b1_mhla_512](../cub/segformer_b1_mhla_512/vis_test.png)

**unet_convnn_fast**: unet [convnn-fast-k9-depthwise], mIoU 0.9281

![unet_convnn_fast](../cub/unet_convnn_fast/vis_test.png)

**unet_mha**: unet [mha], mIoU 0.9278

![unet_mha](../cub/unet_mha/vis_test.png)

**unet**: unet [none], mIoU 0.9265

![unet](../cub/unet/vis_test.png)

**unet_convnn**: unet [convnn-k9-depthwise], mIoU 0.9262

![unet_convnn](../cub/unet_convnn/vis_test.png)

**unet_rep_cla_lv1**: unet [rep-cla], mIoU 0.9261

![unet_rep_cla_lv1](../cub/unet_rep_cla_lv1/vis_test.png)

**unet_rep_mhla_lv1**: unet [rep-mhla], mIoU 0.9260

![unet_rep_mhla_lv1](../cub/unet_rep_mhla_lv1/vis_test.png)

**unet_rep_cla_lv2_blk2_loc3**: unet [rep-cla-blk2-loc3-lv2], mIoU 0.9252

![unet_rep_cla_lv2_blk2_loc3](../cub/unet_rep_cla_lv2_blk2_loc3/vis_test.png)

**unet_convnn_sampled**: unet [convnn-sampled-k9-depthwise-random64], mIoU 0.9251

![unet_convnn_sampled](../cub/unet_convnn_sampled/vis_test.png)

**segformer_b1_cla_512**: segformer-b1 [cla], mIoU 0.9236

![segformer_b1_cla_512](../cub/segformer_b1_cla_512/vis_test.png)

**segformer_b2_mhla**: segformer-b2 [mhla], mIoU 0.9163

![segformer_b2_mhla](../cub/segformer_b2_mhla/vis_test.png)

**unet_rep_kvt_lv1**: unet [rep-kvt-top64], mIoU 0.9158

![unet_rep_kvt_lv1](../cub/unet_rep_kvt_lv1/vis_test.png)

**unet_rep_none_lv1**: unet [rep-none], mIoU 0.9142

![unet_rep_none_lv1](../cub/unet_rep_none_lv1/vis_test.png)

**unet_rep_mha_lv1**: unet [rep-mha], mIoU 0.9138

![unet_rep_mha_lv1](../cub/unet_rep_mha_lv1/vis_test.png)

**segformer_b2_cla**: segformer-b2 [cla], mIoU 0.9107

![segformer_b2_cla](../cub/segformer_b2_cla/vis_test.png)

**segformer_b1_mhla**: segformer-b1 [mhla], mIoU 0.9098

![segformer_b1_mhla](../cub/segformer_b1_mhla/vis_test.png)

**unet_rep_mha_lv2**: unet [rep-mha-lv2], mIoU 0.9088

![unet_rep_mha_lv2](../cub/unet_rep_mha_lv2/vis_test.png)

**unet_rep_mhla_lv2**: unet [rep-mhla-lv2], mIoU 0.9070

![unet_rep_mhla_lv2](../cub/unet_rep_mhla_lv2/vis_test.png)

**unet_rep_cla_lv2_relu**: unet [rep-cla-relu-lv2], mIoU 0.9067

![unet_rep_cla_lv2_relu](../cub/unet_rep_cla_lv2_relu/vis_test.png)

**unet_rep_cla_lv2_blk2**: unet [rep-cla-blk2-lv2], mIoU 0.9066

![unet_rep_cla_lv2_blk2](../cub/unet_rep_cla_lv2_blk2/vis_test.png)

**unet_rep_cla_lv2_softmax**: unet [rep-cla-softmax-lv2], mIoU 0.9062

![unet_rep_cla_lv2_softmax](../cub/unet_rep_cla_lv2_softmax/vis_test.png)

**unet_512**: unet [none], mIoU 0.9052

![unet_512](../cub/unet_512/vis_test.png)

**segformer_b1_cla_softmax**: segformer-b1 [cla-softmax], mIoU 0.9051

![segformer_b1_cla_softmax](../cub/segformer_b1_cla_softmax/vis_test.png)

**unet_rep_cla_lv2**: unet [rep-cla-lv2], mIoU 0.9050

![unet_rep_cla_lv2](../cub/unet_rep_cla_lv2/vis_test.png)

**unet_rep_cla_lv2_hd32**: unet [rep-cla-hd32-lv2], mIoU 0.9047

![unet_rep_cla_lv2_hd32](../cub/unet_rep_cla_lv2_hd32/vis_test.png)

**segformer_b1_cla_relu**: segformer-b1 [cla-relu], mIoU 0.9045

![segformer_b1_cla_relu](../cub/segformer_b1_cla_relu/vis_test.png)

**unet_rep_cla_lv2_d1**: unet [rep-cla-d1-lv2], mIoU 0.9045

![unet_rep_cla_lv2_d1](../cub/unet_rep_cla_lv2_d1/vis_test.png)

**segformer_b1_cla_kv2**: segformer-b1 [cla-kv2], mIoU 0.9023

![segformer_b1_cla_kv2](../cub/segformer_b1_cla_kv2/vis_test.png)

**segformer_b1_cla_convbackend**: segformer-b1 [cla-convbk], mIoU 0.9018

![segformer_b1_cla_convbackend](../cub/segformer_b1_cla_convbackend/vis_test.png)

**segformer_b1_cla**: segformer-b1 [cla], mIoU 0.9012

![segformer_b1_cla](../cub/segformer_b1_cla/vis_test.png)

**segformer_b1_cla_focused**: segformer-b1 [cla-focused], mIoU 0.9001

![segformer_b1_cla_focused](../cub/segformer_b1_cla_focused/vis_test.png)

**segformer_b1_cla_blk4**: segformer-b1 [cla-blk4], mIoU 0.8995

![segformer_b1_cla_blk4](../cub/segformer_b1_cla_blk4/vis_test.png)

**unet_rep_kvt_lv2**: unet [rep-kvt-top64-lv2], mIoU 0.8994

![unet_rep_kvt_lv2](../cub/unet_rep_kvt_lv2/vis_test.png)

**segformer_b0_kvt**: segformer-b0 [kvt-top64], mIoU 0.8989

![segformer_b0_kvt](../cub/segformer_b0_kvt/vis_test.png)

**segformer_b1_cla_loc3**: segformer-b1 [cla-loc3], mIoU 0.8987

![segformer_b1_cla_loc3](../cub/segformer_b1_cla_loc3/vis_test.png)

**segformer_b0_convnn**: segformer-b0 [convnn-k9-depthwise], mIoU 0.8986

![segformer_b0_convnn](../cub/segformer_b0_convnn/vis_test.png)

**segformer_b1_cla_blk2**: segformer-b1 [cla-blk2], mIoU 0.8985

![segformer_b1_cla_blk2](../cub/segformer_b1_cla_blk2/vis_test.png)

**unet_rep_mha_lv3**: unet [rep-mha-lv3], mIoU 0.8982

![unet_rep_mha_lv3](../cub/unet_rep_mha_lv3/vis_test.png)

**segformer_b1_cla_blk2_loc3**: segformer-b1 [cla-blk2-loc3], mIoU 0.8972

![segformer_b1_cla_blk2_loc3](../cub/segformer_b1_cla_blk2_loc3/vis_test.png)

**unet_rep_convnn_sampled_lv1**: unet [rep-convnn-sampled-k9-depthwise-random64], mIoU 0.8954

![unet_rep_convnn_sampled_lv1](../cub/unet_rep_convnn_sampled_lv1/vis_test.png)

**segformer_b0_mhla**: segformer-b0 [mhla], mIoU 0.8927

![segformer_b0_mhla](../cub/segformer_b0_mhla/vis_test.png)

**unet_rep_convnn_lv2**: unet [rep-convnn-k9-depthwise-lv2], mIoU 0.8885

![unet_rep_convnn_lv2](../cub/unet_rep_convnn_lv2/vis_test.png)

**unet_rep_cla_lv3**: unet [rep-cla-lv3], mIoU 0.8852

![unet_rep_cla_lv3](../cub/unet_rep_cla_lv3/vis_test.png)

**unet_rep_mha_lv3_512**: unet [rep-mha-lv3], mIoU 0.8843

![unet_rep_mha_lv3_512](../cub/unet_rep_mha_lv3_512/vis_test.png)

**segformer_b0_cla**: segformer-b0 [cla], mIoU 0.8835

![segformer_b0_cla](../cub/segformer_b0_cla/vis_test.png)

**unet_rep_mhla_lv3**: unet [rep-mhla-lv3], mIoU 0.8830

![unet_rep_mhla_lv3](../cub/unet_rep_mhla_lv3/vis_test.png)

**unet_rep_none_lv2**: unet [rep-none-lv2], mIoU 0.8666

![unet_rep_none_lv2](../cub/unet_rep_none_lv2/vis_test.png)

**unet_rep_convnn_lv1**: unet [rep-convnn-k9-depthwise], mIoU 0.8579

![unet_rep_convnn_lv1](../cub/unet_rep_convnn_lv1/vis_test.png)

**unet_rep_cla_lv3_512**: unet [rep-cla-lv3], mIoU 0.8558

![unet_rep_cla_lv3_512](../cub/unet_rep_cla_lv3_512/vis_test.png)

**segformer_b0_mha**: segformer-b0 [mha], mIoU 0.8547

![segformer_b0_mha](../cub/segformer_b0_mha/vis_test.png)

**unet_rep_none_lv3**: unet [rep-none-lv3], mIoU 0.7933

![unet_rep_none_lv3](../cub/unet_rep_none_lv3/vis_test.png)

**unet_rep_cla_lv5**: unet [rep-cla-lv5], mIoU 0.7644

![unet_rep_cla_lv5](../cub/unet_rep_cla_lv5/vis_test.png)

**segformer_b1_mha_512**: segformer-b1 [mha], mIoU 0.7642

![segformer_b1_mha_512](../cub/segformer_b1_mha_512/vis_test.png)

**unet_rep_mhla_lv5**: unet [rep-mhla-lv5], mIoU 0.7636

![unet_rep_mhla_lv5](../cub/unet_rep_mhla_lv5/vis_test.png)

**segformer_b2_mha**: segformer-b2 [mha], mIoU 0.7517

![segformer_b2_mha](../cub/segformer_b2_mha/vis_test.png)

**segformer_b1_mha**: segformer-b1 [mha], mIoU 0.7476

![segformer_b1_mha](../cub/segformer_b1_mha/vis_test.png)

**unet_rep_cla_lv5_512**: unet [rep-cla-lv5], mIoU 0.7372

![unet_rep_cla_lv5_512](../cub/unet_rep_cla_lv5_512/vis_test.png)

**unet_rep_none_lv5**: unet [rep-none-lv5], mIoU 0.6384

![unet_rep_none_lv5](../cub/unet_rep_none_lv5/vis_test.png)

### Oxford-IIIT Pet

**pspnet_rep_mha**: pspnet [rep-mha], mIoU 0.9802

![pspnet_rep_mha](../pets/pspnet_rep_mha/vis_test.png)

**pspnet_cla**: pspnet [cla], mIoU 0.9793

![pspnet_cla](../pets/pspnet_cla/vis_test.png)

**pspnet_mha**: pspnet [mha], mIoU 0.9792

![pspnet_mha](../pets/pspnet_mha/vis_test.png)

**deeplabv3plus_rep_convnn**: deeplabv3plus [rep-convnn-k9-depthwise], mIoU 0.9792

![deeplabv3plus_rep_convnn](../pets/deeplabv3plus_rep_convnn/vis_test.png)

**pspnet**: pspnet [none], mIoU 0.9790

![pspnet](../pets/pspnet/vis_test.png)

**deeplabv3plus**: deeplabv3plus [none], mIoU 0.9789

![deeplabv3plus](../pets/deeplabv3plus/vis_test.png)

**deeplabv3plus_rep_mha**: deeplabv3plus [rep-mha], mIoU 0.9788

![deeplabv3plus_rep_mha](../pets/deeplabv3plus_rep_mha/vis_test.png)

**pspnet_rep_cla**: pspnet [rep-cla], mIoU 0.9785

![pspnet_rep_cla](../pets/pspnet_rep_cla/vis_test.png)

**deeplabv3plus_rep_cla**: deeplabv3plus [rep-cla], mIoU 0.9783

![deeplabv3plus_rep_cla](../pets/deeplabv3plus_rep_cla/vis_test.png)

**deeplabv3plus_rep_none**: deeplabv3plus [rep-none], mIoU 0.9782

![deeplabv3plus_rep_none](../pets/deeplabv3plus_rep_none/vis_test.png)

**deeplabv3plus_mha**: deeplabv3plus [mha], mIoU 0.9780

![deeplabv3plus_mha](../pets/deeplabv3plus_mha/vis_test.png)

**pspnet_rep_none**: pspnet [rep-none], mIoU 0.9776

![pspnet_rep_none](../pets/pspnet_rep_none/vis_test.png)

**deeplabv3plus_cla**: deeplabv3plus [cla], mIoU 0.9773

![deeplabv3plus_cla](../pets/deeplabv3plus_cla/vis_test.png)

**fcn8s**: fcn8s [none], mIoU 0.9771

![fcn8s](../pets/fcn8s/vis_test.png)

**segnet**: segnet [none], mIoU 0.9745

![segnet](../pets/segnet/vis_test.png)

**unet_mhla_lv3**: unet [mhla-lv3], mIoU 0.9552

![unet_mhla_lv3](../pets/unet_mhla_lv3/vis_test.png)

**unet_mhla**: unet [mhla], mIoU 0.9532

![unet_mhla](../pets/unet_mhla/vis_test.png)

**unet_cla_lv3**: unet [cla-lv3], mIoU 0.9532

![unet_cla_lv3](../pets/unet_cla_lv3/vis_test.png)

**unet_cla**: unet [cla], mIoU 0.9521

![unet_cla](../pets/unet_cla/vis_test.png)

**unet_mha_lv3**: unet [mha-lv3], mIoU 0.9491

![unet_mha_lv3](../pets/unet_mha_lv3/vis_test.png)

**unet_rep_cla_lv2_loc3**: unet [rep-cla-loc3-lv2], mIoU 0.9471

![unet_rep_cla_lv2_loc3](../pets/unet_rep_cla_lv2_loc3/vis_test.png)

**unet_rep_cla_lv2_blk2_loc3**: unet [rep-cla-blk2-loc3-lv2], mIoU 0.9463

![unet_rep_cla_lv2_blk2_loc3](../pets/unet_rep_cla_lv2_blk2_loc3/vis_test.png)

**unet_mha**: unet [mha], mIoU 0.9459

![unet_mha](../pets/unet_mha/vis_test.png)

**unet_rep_mhla_lv1**: unet [rep-mhla], mIoU 0.9457

![unet_rep_mhla_lv1](../pets/unet_rep_mhla_lv1/vis_test.png)

**segformer_b1_mhla_512**: segformer-b1 [mhla], mIoU 0.9449

![segformer_b1_mhla_512](../pets/segformer_b1_mhla_512/vis_test.png)

**unet_rep_cla_lv1**: unet [rep-cla], mIoU 0.9448

![unet_rep_cla_lv1](../pets/unet_rep_cla_lv1/vis_test.png)

**segformer_b2_mhla**: segformer-b2 [mhla], mIoU 0.9442

![segformer_b2_mhla](../pets/segformer_b2_mhla/vis_test.png)

**unet_kvt**: unet [kvt-top64], mIoU 0.9434

![unet_kvt](../pets/unet_kvt/vis_test.png)

**unet_convnn_sampled**: unet [convnn-sampled-k9-depthwise-random64], mIoU 0.9433

![unet_convnn_sampled](../pets/unet_convnn_sampled/vis_test.png)

**unet**: unet [none], mIoU 0.9426

![unet](../pets/unet/vis_test.png)

**unet_convnn**: unet [convnn-k9-depthwise], mIoU 0.9419

![unet_convnn](../pets/unet_convnn/vis_test.png)

**unet_convnn_fast**: unet [convnn-fast-k9-depthwise], mIoU 0.9409

![unet_convnn_fast](../pets/unet_convnn_fast/vis_test.png)

**segformer_b1_mhla**: segformer-b1 [mhla], mIoU 0.9394

![segformer_b1_mhla](../pets/segformer_b1_mhla/vis_test.png)

**unet_rep_mha_lv2**: unet [rep-mha-lv2], mIoU 0.9379

![unet_rep_mha_lv2](../pets/unet_rep_mha_lv2/vis_test.png)

**unet_rep_kvt_lv2**: unet [rep-kvt-top64-lv2], mIoU 0.9378

![unet_rep_kvt_lv2](../pets/unet_rep_kvt_lv2/vis_test.png)

**segformer_b1_cla_512**: segformer-b1 [cla], mIoU 0.9365

![segformer_b1_cla_512](../pets/segformer_b1_cla_512/vis_test.png)

**unet_rep_cla_lv2_blk2**: unet [rep-cla-blk2-lv2], mIoU 0.9358

![unet_rep_cla_lv2_blk2](../pets/unet_rep_cla_lv2_blk2/vis_test.png)

**unet_rep_kvt_lv1**: unet [rep-kvt-top64], mIoU 0.9348

![unet_rep_kvt_lv1](../pets/unet_rep_kvt_lv1/vis_test.png)

**unet_rep_mha_lv1**: unet [rep-mha], mIoU 0.9334

![unet_rep_mha_lv1](../pets/unet_rep_mha_lv1/vis_test.png)

**unet_rep_cla_lv2**: unet [rep-cla-lv2], mIoU 0.9326

![unet_rep_cla_lv2](../pets/unet_rep_cla_lv2/vis_test.png)

**unet_rep_cla_lv2_d1**: unet [rep-cla-d1-lv2], mIoU 0.9320

![unet_rep_cla_lv2_d1](../pets/unet_rep_cla_lv2_d1/vis_test.png)

**unet_rep_none_lv1**: unet [rep-none], mIoU 0.9306

![unet_rep_none_lv1](../pets/unet_rep_none_lv1/vis_test.png)

**unet_rep_cla_lv2_hd32**: unet [rep-cla-hd32-lv2], mIoU 0.9305

![unet_rep_cla_lv2_hd32](../pets/unet_rep_cla_lv2_hd32/vis_test.png)

**unet_rep_cla_lv2_softmax**: unet [rep-cla-softmax-lv2], mIoU 0.9304

![unet_rep_cla_lv2_softmax](../pets/unet_rep_cla_lv2_softmax/vis_test.png)

**unet_rep_mhla_lv2**: unet [rep-mhla-lv2], mIoU 0.9301

![unet_rep_mhla_lv2](../pets/unet_rep_mhla_lv2/vis_test.png)

**unet_rep_cla_lv2_relu**: unet [rep-cla-relu-lv2], mIoU 0.9292

![unet_rep_cla_lv2_relu](../pets/unet_rep_cla_lv2_relu/vis_test.png)

**segformer_b2_cla**: segformer-b2 [cla], mIoU 0.9281

![segformer_b2_cla](../pets/segformer_b2_cla/vis_test.png)

**segformer_b0_kvt**: segformer-b0 [kvt-top64], mIoU 0.9256

![segformer_b0_kvt](../pets/segformer_b0_kvt/vis_test.png)

**unet_512**: unet [none], mIoU 0.9237

![unet_512](../pets/unet_512/vis_test.png)

**segformer_b1_cla_loc3**: segformer-b1 [cla-loc3], mIoU 0.9236

![segformer_b1_cla_loc3](../pets/segformer_b1_cla_loc3/vis_test.png)

**segformer_b1_cla_kv2**: segformer-b1 [cla-kv2], mIoU 0.9235

![segformer_b1_cla_kv2](../pets/segformer_b1_cla_kv2/vis_test.png)

**segformer_b1_cla_softmax**: segformer-b1 [cla-softmax], mIoU 0.9214

![segformer_b1_cla_softmax](../pets/segformer_b1_cla_softmax/vis_test.png)

**segformer_b0_mhla**: segformer-b0 [mhla], mIoU 0.9206

![segformer_b0_mhla](../pets/segformer_b0_mhla/vis_test.png)

**segformer_b0_convnn**: segformer-b0 [convnn-k9-depthwise], mIoU 0.9202

![segformer_b0_convnn](../pets/segformer_b0_convnn/vis_test.png)

**segformer_b1_cla_blk2_loc3**: segformer-b1 [cla-blk2-loc3], mIoU 0.9184

![segformer_b1_cla_blk2_loc3](../pets/segformer_b1_cla_blk2_loc3/vis_test.png)

**segformer_b1_cla_convbackend**: segformer-b1 [cla-convbk], mIoU 0.9176

![segformer_b1_cla_convbackend](../pets/segformer_b1_cla_convbackend/vis_test.png)

**segformer_b1_cla**: segformer-b1 [cla], mIoU 0.9175

![segformer_b1_cla](../pets/segformer_b1_cla/vis_test.png)

**segformer_b1_cla_relu**: segformer-b1 [cla-relu], mIoU 0.9162

![segformer_b1_cla_relu](../pets/segformer_b1_cla_relu/vis_test.png)

**unet_rep_convnn_sampled_lv1**: unet [rep-convnn-sampled-k9-depthwise-random64], mIoU 0.9156

![unet_rep_convnn_sampled_lv1](../pets/unet_rep_convnn_sampled_lv1/vis_test.png)

**segformer_b1_cla_focused**: segformer-b1 [cla-focused], mIoU 0.9140

![segformer_b1_cla_focused](../pets/segformer_b1_cla_focused/vis_test.png)

**unet_rep_convnn_lv2**: unet [rep-convnn-k9-depthwise-lv2], mIoU 0.9109

![unet_rep_convnn_lv2](../pets/unet_rep_convnn_lv2/vis_test.png)

**unet_rep_mhla_lv3**: unet [rep-mhla-lv3], mIoU 0.9101

![unet_rep_mhla_lv3](../pets/unet_rep_mhla_lv3/vis_test.png)

**unet_rep_mha_lv3_512**: unet [rep-mha-lv3], mIoU 0.9099

![unet_rep_mha_lv3_512](../pets/unet_rep_mha_lv3_512/vis_test.png)

**unet_rep_convnn_lv1**: unet [rep-convnn-k9-depthwise], mIoU 0.9093

![unet_rep_convnn_lv1](../pets/unet_rep_convnn_lv1/vis_test.png)

**unet_rep_mha_lv3**: unet [rep-mha-lv3], mIoU 0.9081

![unet_rep_mha_lv3](../pets/unet_rep_mha_lv3/vis_test.png)

**segformer_b1_cla_blk2**: segformer-b1 [cla-blk2], mIoU 0.9054

![segformer_b1_cla_blk2](../pets/segformer_b1_cla_blk2/vis_test.png)

**unet_rep_cla_lv3**: unet [rep-cla-lv3], mIoU 0.9035

![unet_rep_cla_lv3](../pets/unet_rep_cla_lv3/vis_test.png)

**segformer_b1_cla_blk4**: segformer-b1 [cla-blk4], mIoU 0.9021

![segformer_b1_cla_blk4](../pets/segformer_b1_cla_blk4/vis_test.png)

**segformer_b0_cla**: segformer-b0 [cla], mIoU 0.8991

![segformer_b0_cla](../pets/segformer_b0_cla/vis_test.png)

**unet_rep_none_lv2**: unet [rep-none-lv2], mIoU 0.8943

![unet_rep_none_lv2](../pets/unet_rep_none_lv2/vis_test.png)

**unet_rep_cla_lv3_512**: unet [rep-cla-lv3], mIoU 0.8809

![unet_rep_cla_lv3_512](../pets/unet_rep_cla_lv3_512/vis_test.png)

**segformer_b0_mha**: segformer-b0 [mha], mIoU 0.8354

![segformer_b0_mha](../pets/segformer_b0_mha/vis_test.png)

**unet_rep_none_lv3**: unet [rep-none-lv3], mIoU 0.8313

![unet_rep_none_lv3](../pets/unet_rep_none_lv3/vis_test.png)

**segformer_b2_mha**: segformer-b2 [mha], mIoU 0.8212

![segformer_b2_mha](../pets/segformer_b2_mha/vis_test.png)

**segformer_b1_mha**: segformer-b1 [mha], mIoU 0.7958

![segformer_b1_mha](../pets/segformer_b1_mha/vis_test.png)

**unet_rep_mhla_lv5**: unet [rep-mhla-lv5], mIoU 0.7884

![unet_rep_mhla_lv5](../pets/unet_rep_mhla_lv5/vis_test.png)

**unet_rep_cla_lv5**: unet [rep-cla-lv5], mIoU 0.7582

![unet_rep_cla_lv5](../pets/unet_rep_cla_lv5/vis_test.png)

**unet_rep_cla_lv5_512**: unet [rep-cla-lv5], mIoU 0.7166

![unet_rep_cla_lv5_512](../pets/unet_rep_cla_lv5_512/vis_test.png)

**unet_rep_none_lv5**: unet [rep-none-lv5], mIoU 0.6818

![unet_rep_none_lv5](../pets/unet_rep_none_lv5/vis_test.png)

**segformer_b1_mha_512**: segformer-b1 [mha], mIoU 0.6326

![segformer_b1_mha_512](../pets/segformer_b1_mha_512/vis_test.png)

### Pascal VOC 2012 (val)

**deeplabv3plus**: deeplabv3plus [none], mIoU 0.7612

![deeplabv3plus](../voc/deeplabv3plus/vis_test.png)

**deeplabv3plus_rep_mha**: deeplabv3plus [rep-mha], mIoU 0.7549

![deeplabv3plus_rep_mha](../voc/deeplabv3plus_rep_mha/vis_test.png)

**pspnet_mha**: pspnet [mha], mIoU 0.7548

![pspnet_mha](../voc/pspnet_mha/vis_test.png)

**deeplabv3plus_rep_cla**: deeplabv3plus [rep-cla], mIoU 0.7542

![deeplabv3plus_rep_cla](../voc/deeplabv3plus_rep_cla/vis_test.png)

**deeplabv3plus_cla**: deeplabv3plus [cla], mIoU 0.7532

![deeplabv3plus_cla](../voc/deeplabv3plus_cla/vis_test.png)

**deeplabv3plus_rep_convnn**: deeplabv3plus [rep-convnn-k9-depthwise], mIoU 0.7524

![deeplabv3plus_rep_convnn](../voc/deeplabv3plus_rep_convnn/vis_test.png)

**pspnet_rep_mha**: pspnet [rep-mha], mIoU 0.7521

![pspnet_rep_mha](../voc/pspnet_rep_mha/vis_test.png)

**pspnet_rep_cla**: pspnet [rep-cla], mIoU 0.7515

![pspnet_rep_cla](../voc/pspnet_rep_cla/vis_test.png)

**pspnet_cla**: pspnet [cla], mIoU 0.7499

![pspnet_cla](../voc/pspnet_cla/vis_test.png)

**deeplabv3plus_mha**: deeplabv3plus [mha], mIoU 0.7472

![deeplabv3plus_mha](../voc/deeplabv3plus_mha/vis_test.png)

**pspnet**: pspnet [none], mIoU 0.7355

![pspnet](../voc/pspnet/vis_test.png)

**fcn8s**: fcn8s [none], mIoU 0.7063

![fcn8s](../voc/fcn8s/vis_test.png)

**deeplabv3plus_rep_none**: deeplabv3plus [rep-none], mIoU 0.6915

![deeplabv3plus_rep_none](../voc/deeplabv3plus_rep_none/vis_test.png)

**pspnet_rep_none**: pspnet [rep-none], mIoU 0.6767

![pspnet_rep_none](../voc/pspnet_rep_none/vis_test.png)

**segnet**: segnet [none], mIoU 0.6342

![segnet](../voc/segnet/vis_test.png)

**segformer_b1_mhla_512**: segformer-b1 [mhla], mIoU 0.2815

![segformer_b1_mhla_512](../voc/segformer_b1_mhla_512/vis_test.png)

**segformer_b2_mhla**: segformer-b2 [mhla], mIoU 0.2368

![segformer_b2_mhla](../voc/segformer_b2_mhla/vis_test.png)

**segformer_b1_mhla**: segformer-b1 [mhla], mIoU 0.2282

![segformer_b1_mhla](../voc/segformer_b1_mhla/vis_test.png)

**segformer_b1_cla_blk2_loc3**: segformer-b1 [cla-blk2-loc3], mIoU 0.2216

![segformer_b1_cla_blk2_loc3](../voc/segformer_b1_cla_blk2_loc3/vis_test.png)

**segformer_b0_mhla**: segformer-b0 [mhla], mIoU 0.2165

![segformer_b0_mhla](../voc/segformer_b0_mhla/vis_test.png)

**segformer_b1_cla_loc3**: segformer-b1 [cla-loc3], mIoU 0.2155

![segformer_b1_cla_loc3](../voc/segformer_b1_cla_loc3/vis_test.png)

**unet_mhla_lv3**: unet [mhla-lv3], mIoU 0.2048

![unet_mhla_lv3](../voc/unet_mhla_lv3/vis_test.png)

**segformer_b1_cla_512**: segformer-b1 [cla], mIoU 0.2008

![segformer_b1_cla_512](../voc/segformer_b1_cla_512/vis_test.png)

**unet_cla_lv3**: unet [cla-lv3], mIoU 0.1984

![unet_cla_lv3](../voc/unet_cla_lv3/vis_test.png)

**segformer_b0_kvt**: segformer-b0 [kvt-top64], mIoU 0.1967

![segformer_b0_kvt](../voc/segformer_b0_kvt/vis_test.png)

**segformer_b0_convnn**: segformer-b0 [convnn-k9-depthwise], mIoU 0.1927

![segformer_b0_convnn](../voc/segformer_b0_convnn/vis_test.png)

**segformer_b2_cla**: segformer-b2 [cla], mIoU 0.1912

![segformer_b2_cla](../voc/segformer_b2_cla/vis_test.png)

**unet_mha_lv3**: unet [mha-lv3], mIoU 0.1843

![unet_mha_lv3](../voc/unet_mha_lv3/vis_test.png)

**segformer_b1_cla_relu**: segformer-b1 [cla-relu], mIoU 0.1810

![segformer_b1_cla_relu](../voc/segformer_b1_cla_relu/vis_test.png)

**segformer_b1_cla_blk4**: segformer-b1 [cla-blk4], mIoU 0.1796

![segformer_b1_cla_blk4](../voc/segformer_b1_cla_blk4/vis_test.png)

**segformer_b1_cla_blk2**: segformer-b1 [cla-blk2], mIoU 0.1788

![segformer_b1_cla_blk2](../voc/segformer_b1_cla_blk2/vis_test.png)

**unet_rep_cla_lv2_d1**: unet [rep-cla-d1-lv2], mIoU 0.1746

![unet_rep_cla_lv2_d1](../voc/unet_rep_cla_lv2_d1/vis_test.png)

**segformer_b1_cla_convbackend**: segformer-b1 [cla-convbk], mIoU 0.1745

![segformer_b1_cla_convbackend](../voc/segformer_b1_cla_convbackend/vis_test.png)

**unet_rep_mhla_lv3**: unet [rep-mhla-lv3], mIoU 0.1740

![unet_rep_mhla_lv3](../voc/unet_rep_mhla_lv3/vis_test.png)

**segformer_b1_cla_softmax**: segformer-b1 [cla-softmax], mIoU 0.1731

![segformer_b1_cla_softmax](../voc/segformer_b1_cla_softmax/vis_test.png)

**unet_mhla**: unet [mhla], mIoU 0.1730

![unet_mhla](../voc/unet_mhla/vis_test.png)

**segformer_b1_cla**: segformer-b1 [cla], mIoU 0.1725

![segformer_b1_cla](../voc/segformer_b1_cla/vis_test.png)

**unet_rep_none_lv1**: unet [rep-none], mIoU 0.1694

![unet_rep_none_lv1](../voc/unet_rep_none_lv1/vis_test.png)

**unet_rep_cla_lv3**: unet [rep-cla-lv3], mIoU 0.1672

![unet_rep_cla_lv3](../voc/unet_rep_cla_lv3/vis_test.png)

**segformer_b1_cla_kv2**: segformer-b1 [cla-kv2], mIoU 0.1660

![segformer_b1_cla_kv2](../voc/segformer_b1_cla_kv2/vis_test.png)

**unet_rep_cla_lv2_loc3**: unet [rep-cla-loc3-lv2], mIoU 0.1638

![unet_rep_cla_lv2_loc3](../voc/unet_rep_cla_lv2_loc3/vis_test.png)

**segformer_b1_cla_focused**: segformer-b1 [cla-focused], mIoU 0.1608

![segformer_b1_cla_focused](../voc/segformer_b1_cla_focused/vis_test.png)

**unet_rep_mha_lv3**: unet [rep-mha-lv3], mIoU 0.1591

![unet_rep_mha_lv3](../voc/unet_rep_mha_lv3/vis_test.png)

**segformer_b0_cla**: segformer-b0 [cla], mIoU 0.1575

![segformer_b0_cla](../voc/segformer_b0_cla/vis_test.png)

**unet_cla**: unet [cla], mIoU 0.1564

![unet_cla](../voc/unet_cla/vis_test.png)

**unet**: unet [none], mIoU 0.1543

![unet](../voc/unet/vis_test.png)

**unet_rep_cla_lv2_blk2_loc3**: unet [rep-cla-blk2-loc3-lv2], mIoU 0.1502

![unet_rep_cla_lv2_blk2_loc3](../voc/unet_rep_cla_lv2_blk2_loc3/vis_test.png)

**unet_rep_cla_lv1**: unet [rep-cla], mIoU 0.1478

![unet_rep_cla_lv1](../voc/unet_rep_cla_lv1/vis_test.png)

**unet_rep_cla_lv2_relu**: unet [rep-cla-relu-lv2], mIoU 0.1441

![unet_rep_cla_lv2_relu](../voc/unet_rep_cla_lv2_relu/vis_test.png)

**unet_kvt**: unet [kvt-top64], mIoU 0.1426

![unet_kvt](../voc/unet_kvt/vis_test.png)

**unet_rep_mhla_lv1**: unet [rep-mhla], mIoU 0.1365

![unet_rep_mhla_lv1](../voc/unet_rep_mhla_lv1/vis_test.png)

**unet_rep_kvt_lv2**: unet [rep-kvt-top64-lv2], mIoU 0.1353

![unet_rep_kvt_lv2](../voc/unet_rep_kvt_lv2/vis_test.png)

**unet_rep_mhla_lv2**: unet [rep-mhla-lv2], mIoU 0.1344

![unet_rep_mhla_lv2](../voc/unet_rep_mhla_lv2/vis_test.png)

**unet_convnn**: unet [convnn-k9-depthwise], mIoU 0.1336

![unet_convnn](../voc/unet_convnn/vis_test.png)

**unet_rep_none_lv2**: unet [rep-none-lv2], mIoU 0.1336

![unet_rep_none_lv2](../voc/unet_rep_none_lv2/vis_test.png)

**unet_convnn_sampled**: unet [convnn-sampled-k9-depthwise-random64], mIoU 0.1334

![unet_convnn_sampled](../voc/unet_convnn_sampled/vis_test.png)

**unet_rep_cla_lv2_softmax**: unet [rep-cla-softmax-lv2], mIoU 0.1330

![unet_rep_cla_lv2_softmax](../voc/unet_rep_cla_lv2_softmax/vis_test.png)

**unet_rep_cla_lv2**: unet [rep-cla-lv2], mIoU 0.1291

![unet_rep_cla_lv2](../voc/unet_rep_cla_lv2/vis_test.png)

**unet_convnn_fast**: unet [convnn-fast-k9-depthwise], mIoU 0.1279

![unet_convnn_fast](../voc/unet_convnn_fast/vis_test.png)

**unet_rep_cla_lv2_hd32**: unet [rep-cla-hd32-lv2], mIoU 0.1274

![unet_rep_cla_lv2_hd32](../voc/unet_rep_cla_lv2_hd32/vis_test.png)

**unet_rep_cla_lv2_blk2**: unet [rep-cla-blk2-lv2], mIoU 0.1261

![unet_rep_cla_lv2_blk2](../voc/unet_rep_cla_lv2_blk2/vis_test.png)

**unet_rep_cla_lv3_512**: unet [rep-cla-lv3], mIoU 0.1244

![unet_rep_cla_lv3_512](../voc/unet_rep_cla_lv3_512/vis_test.png)

**unet_mha**: unet [mha], mIoU 0.1235

![unet_mha](../voc/unet_mha/vis_test.png)

**unet_rep_mha_lv2**: unet [rep-mha-lv2], mIoU 0.1224

![unet_rep_mha_lv2](../voc/unet_rep_mha_lv2/vis_test.png)

**unet_rep_mha_lv1**: unet [rep-mha], mIoU 0.1172

![unet_rep_mha_lv1](../voc/unet_rep_mha_lv1/vis_test.png)

**unet_512**: unet [none], mIoU 0.1110

![unet_512](../voc/unet_512/vis_test.png)

**unet_rep_mha_lv3_512**: unet [rep-mha-lv3], mIoU 0.1083

![unet_rep_mha_lv3_512](../voc/unet_rep_mha_lv3_512/vis_test.png)

**unet_rep_convnn_sampled_lv1**: unet [rep-convnn-sampled-k9-depthwise-random64], mIoU 0.1053

![unet_rep_convnn_sampled_lv1](../voc/unet_rep_convnn_sampled_lv1/vis_test.png)

**segformer_b0_mha**: segformer-b0 [mha], mIoU 0.1036

![segformer_b0_mha](../voc/segformer_b0_mha/vis_test.png)

**unet_rep_convnn_lv2**: unet [rep-convnn-k9-depthwise-lv2], mIoU 0.1020

![unet_rep_convnn_lv2](../voc/unet_rep_convnn_lv2/vis_test.png)

**unet_rep_kvt_lv1**: unet [rep-kvt-top64], mIoU 0.1020

![unet_rep_kvt_lv1](../voc/unet_rep_kvt_lv1/vis_test.png)

**unet_rep_mhla_lv5**: unet [rep-mhla-lv5], mIoU 0.1006

![unet_rep_mhla_lv5](../voc/unet_rep_mhla_lv5/vis_test.png)

**unet_rep_convnn_lv1**: unet [rep-convnn-k9-depthwise], mIoU 0.0947

![unet_rep_convnn_lv1](../voc/unet_rep_convnn_lv1/vis_test.png)

**unet_rep_cla_lv5**: unet [rep-cla-lv5], mIoU 0.0920

![unet_rep_cla_lv5](../voc/unet_rep_cla_lv5/vis_test.png)

**unet_rep_cla_lv5_512**: unet [rep-cla-lv5], mIoU 0.0851

![unet_rep_cla_lv5_512](../voc/unet_rep_cla_lv5_512/vis_test.png)

**unet_rep_none_lv3**: unet [rep-none-lv3], mIoU 0.0767

![unet_rep_none_lv3](../voc/unet_rep_none_lv3/vis_test.png)

**segformer_b2_mha**: segformer-b2 [mha], mIoU 0.0528

![segformer_b2_mha](../voc/segformer_b2_mha/vis_test.png)

**segformer_b1_mha**: segformer-b1 [mha], mIoU 0.0473

![segformer_b1_mha](../voc/segformer_b1_mha/vis_test.png)

**unet_rep_none_lv5**: unet [rep-none-lv5], mIoU 0.0403

![unet_rep_none_lv5](../voc/unet_rep_none_lv5/vis_test.png)

**segformer_b1_mha_512**: segformer-b1 [mha], mIoU 0.0372

![segformer_b1_mha_512](../voc/segformer_b1_mha_512/vis_test.png)
