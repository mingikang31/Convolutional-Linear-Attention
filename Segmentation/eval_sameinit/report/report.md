# Segmentation results

402 evaluated runs, generated 2026-12-31 21:38. Test split at each image's original resolution (VOC: val). mIoU over all classes, background included; fg IoU = foreground class (CUB, Pets). Best value per column in **bold**.

## Experiment scripts

- `01_baselines`: Classic models without attention, and SegFormer-B1
- `02_conv_replace`: Convolutions replaced by attention (--attn-mode replace)
- `03_attention_insert`: Attention added after the convolutions (--attn-mode insert)
- `04_segformer`: SegFormer B0 / B1 / B2 with interchangeable attention
- `05_cla_ablations`: CLA ablations (SegFormer-B1 and U-Net with CLA stages)
- `06_resolution`: 512 px training (batch 8)
- `07_flick`: FLICK, the four diffusion / 3D configurations
- `08_flick_seeds`: FLICK, seeds 1 and 2 (SegFormer-B2, PSPNet)
- `09_flick_512`: FLICK at 512 px (SegFormer-B1, batch 8)
- `10_seeds`: Seeds 1 and 2: SegFormer-B2 and PSPNet
- `segformer_b1_sameinit`: SegFormer-B1, same attention init and LayerNorm after the mha K/V reduction

## 1. Best configuration per dataset

| dataset | config | model | attention | mIoU | fg IoU | params (M) |
|---|---|---|---|---|---|---|
| CUB-200-2011 | deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | 0.9525 | 0.9175 | 26.4 |
| Oxford-IIIT Pet | pspnet_rep_cla_s2 | pspnet | rep-cla | 0.9793 | 0.9728 | 28.8 |
| Pascal VOC 2012 (val) | pspnet_rep_mha_s1 | pspnet | rep-mha | 0.7609 | - | 28.8 |

## 2. All configurations across datasets

Ranked by the mean mIoU over the datasets a configuration has run on (n = how many).

| config | model | attention | cub | pets | voc | mean | n | params (M) |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9508 | 0.9785 | 0.7608 | **0.8967** | 3 | 41.2 |
| deeplabv3plus | deeplabv3plus | none | 0.9516 | 0.9790 | 0.7588 | 0.8965 | 3 | 40.4 |
| pspnet_rep_mha_s1 | pspnet | rep-mha | 0.9474 | 0.9788 | **0.7609** | 0.8957 | 3 | 28.8 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9521 | 0.9781 | 0.7568 | 0.8957 | 3 | 26.4 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 0.9522 | 0.9786 | 0.7550 | 0.8953 | 3 | 26.5 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9513 | 0.9773 | 0.7565 | 0.8950 | 3 | 41.2 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9523 | 0.9785 | 0.7526 | 0.8945 | 3 | 26.4 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9517 | 0.9778 | 0.7524 | 0.8940 | 3 | 26.4 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9470 | 0.9785 | 0.7556 | 0.8937 | 3 | 28.8 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 0.9521 | 0.9788 | 0.7477 | 0.8929 | 3 | 26.5 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 0.9471 | 0.9779 | 0.7528 | 0.8926 | 3 | 29.3 |
| pspnet_rep_flick_linear_s1 | pspnet | rep-flick-sector1 | 0.9471 | 0.9783 | 0.7522 | 0.8925 | 3 | 29.3 |
| pspnet_mha | pspnet | mha | 0.9482 | 0.9791 | 0.7500 | 0.8924 | 3 | 49.8 |
| pspnet_cla | pspnet | cla | 0.9484 | 0.9789 | 0.7497 | 0.8923 | 3 | 49.8 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9470 | 0.9788 | 0.7511 | 0.8923 | 3 | 28.8 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 0.9522 | 0.9780 | 0.7459 | 0.8920 | 3 | 26.5 |
| pspnet_rep_cla_s2 | pspnet | rep-cla | 0.9467 | **0.9793** | 0.7495 | 0.8918 | 3 | 28.8 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 0.9473 | 0.9784 | 0.7483 | 0.8914 | 3 | 28.8 |
| pspnet_s1 | pspnet | none | 0.9474 | 0.9784 | 0.7479 | 0.8913 | 3 | 46.6 |
| pspnet_rep_flick_linear_s2 | pspnet | rep-flick-sector1 | 0.9471 | 0.9785 | 0.7479 | 0.8912 | 3 | 29.3 |
| pspnet_s2 | pspnet | none | 0.9475 | 0.9792 | 0.7468 | 0.8911 | 3 | 46.6 |
| pspnet_rep_mha_s2 | pspnet | rep-mha | 0.9472 | 0.9791 | 0.7469 | 0.8911 | 3 | 28.8 |
| pspnet_rep_flick_conv3_s1 | pspnet | rep-flick-conv3-r8 | 0.9473 | 0.9780 | 0.7461 | 0.8905 | 3 | 29.3 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 0.9472 | 0.9785 | 0.7453 | 0.8903 | 3 | 29.3 |
| pspnet_rep_flick_regional2_s2 | pspnet | rep-flick-sector2 | 0.9471 | 0.9786 | 0.7447 | 0.8901 | 3 | 29.3 |
| pspnet_rep_flick_conv3_s2 | pspnet | rep-flick-conv3-r8 | 0.9473 | 0.9791 | 0.7420 | 0.8894 | 3 | 29.3 |
| pspnet_rep_flick_regional2_s1 | pspnet | rep-flick-sector2 | 0.9471 | 0.9783 | 0.7400 | 0.8885 | 3 | 29.3 |
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | **0.9525** | 0.9789 | 0.7315 | 0.8876 | 3 | 26.4 |
| pspnet | pspnet | none | 0.9476 | 0.9789 | 0.7346 | 0.8870 | 3 | 46.6 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 0.9469 | 0.9782 | 0.7333 | 0.8862 | 3 | 29.3 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 0.9477 | 0.9779 | 0.7072 | 0.8776 | 3 | 28.3 |
| pspnet_rep_flick_static3_s1 | pspnet | rep-flick-static3 | 0.9475 | 0.9785 | 0.7066 | 0.8775 | 3 | 28.3 |
| pspnet_rep_flick_static3_s2 | pspnet | rep-flick-static3 | 0.9476 | 0.9783 | 0.7008 | 0.8756 | 3 | 28.3 |
| fcn8s | fcn8s | none | 0.9427 | 0.9771 | 0.7042 | 0.8747 | 3 | 33.0 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9517 | 0.9778 | 0.6924 | 0.8740 | 3 | 25.9 |
| pspnet_rep_none | pspnet | rep-none | 0.9467 | 0.9776 | 0.6763 | 0.8669 | 3 | 26.7 |
| segnet | segnet | none | 0.9514 | 0.9750 | 0.6279 | 0.8515 | 3 | 29.5 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9285 | 0.9458 | 0.2697 | 0.7147 | 3 | 11.8 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9295 | 0.9474 | 0.2665 | 0.7145 | 3 | 11.8 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 0.9237 | 0.9430 | 0.2767 | 0.7145 | 3 | 11.4 |
| segformer_b2_flick_static3_s2 | segformer-b2 | flick-static3 | 0.9103 | 0.9316 | 0.2871 | 0.7097 | 3 | 19.8 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 0.9144 | 0.9418 | 0.2675 | 0.7079 | 3 | 20.4 |
| segformer_b2_cla | segformer-b2 | cla | 0.9163 | 0.9413 | 0.2590 | 0.7055 | 3 | 20.4 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 0.9169 | 0.9423 | 0.2555 | 0.7049 | 3 | 20.4 |
| segformer_b2_flick_static3_s1 | segformer-b2 | flick-static3 | 0.9102 | 0.9316 | 0.2690 | 0.7036 | 3 | 19.8 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9148 | 0.9406 | 0.2545 | 0.7033 | 3 | 20.4 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 0.9096 | 0.9349 | 0.2634 | 0.7026 | 3 | 19.8 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9107 | 0.9381 | 0.2586 | 0.7025 | 3 | 11.8 |
| segformer_b2_mha_s2 | segformer-b2 | mha | 0.9098 | 0.9412 | 0.2556 | 0.7022 | 3 | 24.7 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 0.9231 | 0.9406 | 0.2419 | 0.7018 | 3 | 12.6 |
| segformer_b2_mha_s1 | segformer-b2 | mha | 0.9124 | 0.9399 | 0.2499 | 0.7007 | 3 | 24.7 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9143 | 0.9382 | 0.2468 | 0.6998 | 3 | 11.8 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.9190 | 0.9373 | 0.2407 | 0.6990 | 3 | 13.7 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9081 | 0.9346 | 0.2529 | 0.6986 | 3 | 11.8 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 0.9056 | 0.9305 | 0.2589 | 0.6983 | 3 | 11.4 |
| segformer_b1_cla | segformer-b1 | cla | 0.9105 | 0.9339 | 0.2487 | 0.6977 | 3 | 11.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9141 | 0.9353 | 0.2414 | 0.6969 | 3 | 11.8 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9122 | 0.9345 | 0.2403 | 0.6957 | 3 | 11.8 |
| segformer_b2_mha | segformer-b2 | mha | 0.9059 | 0.9367 | 0.2436 | 0.6954 | 3 | 24.7 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9326 | 0.9537 | 0.1966 | 0.6943 | 3 | 47.6 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9327 | 0.9536 | 0.1944 | 0.6936 | 3 | 47.6 |
| segformer_b1_mha | segformer-b1 | mha | 0.9053 | 0.9343 | 0.2401 | 0.6933 | 3 | 13.7 |
| unet_mhla | unet | mhla | 0.9328 | 0.9525 | 0.1934 | 0.6929 | 3 | 43.7 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9094 | 0.9384 | 0.2300 | 0.6926 | 3 | 16.4 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9097 | 0.9380 | 0.2299 | 0.6925 | 3 | 11.8 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9096 | 0.9323 | 0.2338 | 0.6919 | 3 | 11.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9124 | 0.9315 | 0.2296 | 0.6912 | 3 | 11.8 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9115 | 0.9309 | 0.2306 | 0.6910 | 3 | 11.8 |
| segformer_b2_flick_linear_s1 | segformer-b2 | flick-sector1 | 0.9104 | 0.9335 | 0.2274 | 0.6904 | 3 | 21.9 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 0.9240 | 0.9358 | 0.2107 | 0.6902 | 3 | 12.6 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 0.9183 | 0.9359 | 0.2085 | 0.6875 | 3 | 12.6 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 0.9066 | 0.9238 | 0.2294 | 0.6866 | 3 | 21.9 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9296 | 0.9510 | 0.1764 | 0.6857 | 3 | 47.6 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 0.9108 | 0.9312 | 0.2144 | 0.6855 | 3 | 21.9 |
| segformer_b2_flick_conv3_s1 | segformer-b2 | flick-conv3-r8 | 0.9106 | 0.9306 | 0.2130 | 0.6847 | 3 | 21.9 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 0.9097 | 0.9305 | 0.2098 | 0.6833 | 3 | 21.9 |
| segformer_b2_flick_regional2_s1 | segformer-b2 | flick-sector2 | 0.9067 | 0.9268 | 0.2163 | 0.6833 | 3 | 21.9 |
| segformer_b2_flick_linear_s2 | segformer-b2 | flick-sector1 | 0.9094 | 0.9297 | 0.2106 | 0.6832 | 3 | 21.9 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9261 | 0.9459 | 0.1746 | 0.6822 | 3 | 34.2 |
| unet_flick_linear | unet | flick-sector1 | 0.9326 | 0.9509 | 0.1624 | 0.6820 | 3 | 44.7 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 0.9175 | 0.9406 | 0.1877 | 0.6819 | 3 | 35.8 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9280 | 0.9471 | 0.1663 | 0.6804 | 3 | 32.7 |
| segformer_b2_flick_conv3_s2 | segformer-b2 | flick-conv3-r8 | 0.9052 | 0.9334 | 0.2011 | 0.6799 | 3 | 21.9 |
| unet_flick_static3 | unet | flick-static3 | 0.9311 | 0.9480 | 0.1586 | 0.6792 | 3 | 42.2 |
| unet_flick_regional2 | unet | flick-sector2 | 0.9318 | 0.9486 | 0.1568 | 0.6791 | 3 | 44.7 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 0.9321 | 0.9507 | 0.1528 | 0.6786 | 3 | 44.7 |
| segformer_b0_mha | segformer-b0 | mha | 0.8984 | 0.9246 | 0.2117 | 0.6782 | 3 | 3.7 |
| unet_cla | unet | cla | 0.9335 | 0.9517 | 0.1487 | 0.6780 | 3 | 43.7 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.8924 | 0.9179 | 0.2202 | 0.6768 | 3 | 3.3 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.8984 | 0.9213 | 0.2102 | 0.6767 | 3 | 3.2 |
| segformer_b0_cla | segformer-b0 | cla | 0.8944 | 0.9205 | 0.2150 | 0.6766 | 3 | 3.3 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 0.9015 | 0.9235 | 0.2047 | 0.6766 | 3 | 12.6 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.8967 | 0.9236 | 0.2036 | 0.6746 | 3 | 3.3 |
| unet | unet | none | 0.9259 | 0.9427 | 0.1554 | 0.6746 | 3 | 31.0 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 0.9042 | 0.9235 | 0.1940 | 0.6739 | 3 | 12.6 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9261 | 0.9458 | 0.1459 | 0.6726 | 3 | 34.2 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 0.8987 | 0.9216 | 0.1961 | 0.6722 | 3 | 12.6 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9074 | 0.9318 | 0.1701 | 0.6698 | 3 | 32.7 |
| unet_rep_none_lv1 | unet | rep-none | 0.9139 | 0.9315 | 0.1612 | 0.6689 | 3 | 25.8 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9051 | 0.9348 | 0.1652 | 0.6683 | 3 | 20.0 |
| segformer_b2_flick_regional2_s2 | segformer-b2 | flick-sector2 | 0.9013 | 0.9206 | 0.1815 | 0.6678 | 3 | 21.9 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9259 | 0.9452 | 0.1295 | 0.6669 | 3 | 32.7 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 0.9237 | 0.9435 | 0.1325 | 0.6666 | 3 | 28.7 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9283 | 0.9420 | 0.1285 | 0.6663 | 3 | 43.7 |
| unet_mha | unet | mha | 0.9282 | 0.9445 | 0.1250 | 0.6659 | 3 | 43.7 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9261 | 0.9432 | 0.1276 | 0.6656 | 3 | 43.7 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9280 | 0.9420 | 0.1241 | 0.6647 | 3 | 43.7 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9054 | 0.9298 | 0.1536 | 0.6629 | 3 | 32.7 |
| unet_kvt | unet | kvt-top64 | 0.9281 | 0.9415 | 0.1173 | 0.6623 | 3 | 43.7 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9111 | 0.9315 | 0.1420 | 0.6616 | 3 | 32.7 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9070 | 0.9292 | 0.1428 | 0.6597 | 3 | 32.7 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.8841 | 0.9175 | 0.1775 | 0.6597 | 3 | 32.3 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.8827 | 0.9147 | 0.1735 | 0.6570 | 3 | 32.3 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 0.9044 | 0.9282 | 0.1370 | 0.6565 | 3 | 35.8 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9111 | 0.9279 | 0.1285 | 0.6559 | 3 | 32.7 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9162 | 0.9332 | 0.1174 | 0.6556 | 3 | 34.2 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.8889 | 0.9225 | 0.1543 | 0.6552 | 3 | 32.3 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9091 | 0.9290 | 0.1243 | 0.6541 | 3 | 32.7 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 0.8998 | 0.9275 | 0.1338 | 0.6537 | 3 | 35.8 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.8964 | 0.9360 | 0.1227 | 0.6517 | 3 | 32.7 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9181 | 0.9331 | 0.0953 | 0.6488 | 3 | 34.2 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9089 | 0.9324 | 0.1042 | 0.6485 | 3 | 32.7 |
| unet_512 | unet | none | 0.9043 | 0.9248 | 0.1136 | 0.6476 | 3 | 31.0 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.8967 | 0.9277 | 0.0892 | 0.6379 | 3 | 34.2 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8670 | 0.8943 | 0.1336 | 0.6316 | 3 | 20.0 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.8731 | 0.9155 | 0.1009 | 0.6298 | 3 | 34.2 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8685 | 0.8827 | 0.1291 | 0.6268 | 3 | 32.3 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.8742 | 0.9075 | 0.0881 | 0.6233 | 3 | 32.3 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.8528 | 0.9095 | 0.1009 | 0.6211 | 3 | 32.6 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7742 | 0.8339 | 0.0959 | 0.5680 | 3 | 32.2 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.7918 | 0.8313 | 0.0756 | 0.5662 | 3 | 18.6 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7809 | 0.8210 | 0.0927 | 0.5649 | 3 | 32.2 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7493 | 0.7152 | 0.0878 | 0.5174 | 3 | 32.2 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6379 | 0.6725 | 0.0388 | 0.4497 | 3 | 18.2 |

## 3. Leaderboard per dataset

val = validation mIoU (held-out 10% of the training split) of the evaluated checkpoint; best val = best during training (epoch). ms/img: inference at batch 1. train h: training time without validation.

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | mDice | pix acc | val | best val (ep) | params (M) | ms/img | train h | peak GiB | px | epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | **0.9525** | **0.9175** | **0.9753** | 0.9890 | 0.9528 | 0.9528 (50) | 26.4 | 7.6 | 0.20 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9523 | 0.9171 | 0.9752 | **0.9890** | 0.9525 | 0.9525 (40) | 26.4 | 7.7 | 0.20 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 0.9522 | 0.9170 | 0.9752 | 0.9889 | 0.9529 | 0.9530 (45) | 26.5 | 9.0 | 0.22 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 0.9522 | 0.9170 | 0.9752 | 0.9889 | 0.9525 | 0.9525 (50) | 26.5 | 8.4 | 0.21 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9521 | 0.9169 | 0.9751 | 0.9889 | 0.9526 | 0.9526 (50) | 26.4 | 8.4 | 0.21 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 0.9521 | 0.9169 | 0.9751 | 0.9889 | 0.9511 | 0.9522 (45) | 26.5 | 9.2 | 0.22 | 1.9 | 256 | 50 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9517 | 0.9162 | 0.9749 | 0.9888 | 0.9517 | 0.9519 (40) | 26.4 | 8.0 | 0.22 | 2.0 | 256 | 50 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9517 | 0.9161 | 0.9749 | 0.9888 | 0.9516 | 0.9522 (45) | 25.9 | 6.9 | 0.18 | 1.8 | 256 | 50 |
| deeplabv3plus | deeplabv3plus | none | 0.9516 | 0.9160 | 0.9749 | 0.9888 | 0.9518 | 0.9518 (50) | 40.3 | 7.7 | 0.21 | 2.1 | 256 | 50 |
| segnet | segnet | none | 0.9514 | 0.9157 | 0.9748 | 0.9887 | 0.9500 | 0.9505 (40) | 29.4 | **3.7** | 0.31 | 3.6 | 256 | 50 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9513 | 0.9155 | 0.9747 | 0.9888 | 0.9523 | 0.9523 (50) | 41.1 | 8.0 | 0.22 | 2.1 | 256 | 50 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9508 | 0.9147 | 0.9745 | 0.9886 | 0.9522 | 0.9522 (50) | 41.1 | 8.2 | 0.22 | 2.1 | 256 | 50 |
| pspnet_cla | pspnet | cla | 0.9484 | 0.9104 | 0.9731 | 0.9880 | 0.9488 | 0.9488 (50) | 49.8 | 8.3 | 0.46 | 3.5 | 256 | 50 |
| pspnet_mha | pspnet | mha | 0.9482 | 0.9100 | 0.9730 | 0.9880 | 0.9488 | 0.9488 (50) | 49.8 | 8.3 | 0.45 | 3.5 | 256 | 50 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 0.9477 | 0.9093 | 0.9728 | 0.9879 | 0.9478 | 0.9478 (50) | 28.3 | 8.1 | 0.27 | 3.0 | 256 | 50 |
| pspnet_rep_flick_static3_s2 | pspnet | rep-flick-static3 | 0.9476 | 0.9090 | 0.9727 | 0.9878 | 0.9480 | 0.9483 (45) | 28.3 | 8.1 | 0.27 | 3.0 | 256 | 50 |
| pspnet | pspnet | none | 0.9476 | 0.9090 | 0.9727 | 0.9878 | 0.9480 | 0.9480 (50) | 46.6 | 7.7 | 0.43 | 3.5 | 256 | 50 |
| pspnet_s2 | pspnet | none | 0.9475 | 0.9089 | 0.9726 | 0.9878 | 0.9485 | 0.9485 (50) | 46.6 | 7.7 | 0.43 | 3.5 | 256 | 50 |
| pspnet_rep_flick_static3_s1 | pspnet | rep-flick-static3 | 0.9475 | 0.9088 | 0.9726 | 0.9878 | 0.9469 | 0.9469 (50) | 28.3 | 8.1 | 0.27 | 3.0 | 256 | 50 |
| pspnet_s1 | pspnet | none | 0.9474 | 0.9088 | 0.9726 | 0.9878 | 0.9478 | 0.9478 (50) | 46.6 | 7.6 | 0.43 | 3.5 | 256 | 50 |
| pspnet_rep_mha_s1 | pspnet | rep-mha | 0.9474 | 0.9087 | 0.9726 | 0.9878 | 0.9466 | 0.9466 (50) | 28.8 | 7.4 | 0.26 | 3.0 | 256 | 50 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 0.9473 | 0.9086 | 0.9725 | 0.9878 | 0.9462 | 0.9462 (50) | 28.8 | 8.0 | 0.28 | 3.3 | 256 | 50 |
| pspnet_rep_flick_conv3_s1 | pspnet | rep-flick-conv3-r8 | 0.9473 | 0.9085 | 0.9725 | 0.9878 | 0.9467 | 0.9467 (50) | 29.3 | 9.2 | 0.30 | 4.0 | 256 | 50 |
| pspnet_rep_flick_conv3_s2 | pspnet | rep-flick-conv3-r8 | 0.9473 | 0.9085 | 0.9725 | 0.9878 | 0.9472 | 0.9472 (50) | 29.3 | 9.2 | 0.30 | 4.0 | 256 | 50 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 0.9472 | 0.9084 | 0.9725 | 0.9878 | 0.9469 | 0.9471 (45) | 29.3 | 9.1 | 0.30 | 4.0 | 256 | 50 |
| pspnet_rep_mha_s2 | pspnet | rep-mha | 0.9472 | 0.9083 | 0.9725 | 0.9877 | 0.9474 | 0.9478 (45) | 28.8 | 7.3 | 0.27 | 3.0 | 256 | 50 |
| pspnet_rep_flick_regional2_s1 | pspnet | rep-flick-sector2 | 0.9471 | 0.9082 | 0.9724 | 0.9877 | 0.9464 | 0.9464 (50) | 29.3 | 9.2 | 0.30 | 3.4 | 256 | 50 |
| pspnet_rep_flick_linear_s1 | pspnet | rep-flick-sector1 | 0.9471 | 0.9082 | 0.9724 | 0.9877 | 0.9465 | 0.9465 (50) | 29.3 | 8.8 | 0.29 | 3.3 | 256 | 50 |
| pspnet_rep_flick_regional2_s2 | pspnet | rep-flick-sector2 | 0.9471 | 0.9081 | 0.9724 | 0.9877 | 0.9471 | 0.9471 (50) | 29.3 | 9.2 | 0.30 | 3.4 | 256 | 50 |
| pspnet_rep_flick_linear_s2 | pspnet | rep-flick-sector1 | 0.9471 | 0.9081 | 0.9724 | 0.9877 | 0.9471 | 0.9471 (50) | 29.3 | 8.8 | 0.29 | 3.3 | 256 | 50 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 0.9471 | 0.9081 | 0.9724 | 0.9877 | 0.9468 | 0.9471 (45) | 29.3 | 8.8 | 0.29 | 3.3 | 256 | 50 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9470 | 0.9080 | 0.9724 | 0.9877 | 0.9469 | 0.9469 (50) | 28.8 | 8.0 | 0.28 | 3.3 | 256 | 50 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9470 | 0.9080 | 0.9724 | 0.9877 | 0.9476 | 0.9476 (45) | 28.8 | 7.3 | 0.26 | 3.0 | 256 | 50 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 0.9469 | 0.9079 | 0.9723 | 0.9877 | 0.9471 | 0.9471 (50) | 29.3 | 9.2 | 0.30 | 3.4 | 256 | 50 |
| pspnet_rep_cla_s2 | pspnet | rep-cla | 0.9467 | 0.9075 | 0.9722 | 0.9876 | 0.9475 | 0.9475 (45) | 28.8 | 7.9 | 0.27 | 3.3 | 256 | 50 |
| pspnet_rep_none | pspnet | rep-none | 0.9467 | 0.9075 | 0.9722 | 0.9876 | 0.9474 | 0.9475 (45) | 26.7 | 6.6 | 0.23 | 2.7 | 256 | 50 |
| fcn8s | fcn8s | none | 0.9427 | 0.9006 | 0.9700 | 0.9866 | 0.9435 | 0.9435 (50) | 33.0 | 6.4 | 0.17 | 1.5 | 256 | 50 |
| unet_cla | unet | cla | 0.9335 | 0.8849 | 0.9650 | 0.9843 | 0.9317 | 0.9317 (50) | 43.7 | 4.8 | 0.38 | 4.8 | 256 | 50 |
| unet_mhla | unet | mhla | 0.9328 | 0.8836 | 0.9646 | 0.9841 | 0.9320 | 0.9320 (50) | 43.7 | 4.7 | 0.38 | 4.8 | 256 | 50 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9327 | 0.8836 | 0.9645 | 0.9841 | 0.9297 | 0.9297 (50) | 47.6 | 7.4 | 0.48 | 6.4 | 256 | 50 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9326 | 0.8834 | 0.9645 | 0.9840 | 0.9316 | 0.9316 (50) | 47.6 | 7.2 | 0.48 | 6.3 | 256 | 50 |
| unet_flick_linear | unet | flick-sector1 | 0.9326 | 0.8833 | 0.9645 | 0.9841 | 0.9327 | 0.9327 (50) | 44.7 | 5.2 | 0.39 | 4.8 | 256 | 50 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 0.9321 | 0.8824 | 0.9642 | 0.9840 | 0.9299 | 0.9299 (50) | 44.7 | 5.5 | 0.41 | 4.9 | 256 | 50 |
| unet_flick_regional2 | unet | flick-sector2 | 0.9318 | 0.8820 | 0.9640 | 0.9839 | 0.9275 | 0.9275 (50) | 44.7 | 5.4 | 0.39 | 4.8 | 256 | 50 |
| unet_flick_static3 | unet | flick-static3 | 0.9311 | 0.8807 | 0.9636 | 0.9837 | 0.9282 | 0.9282 (50) | 42.2 | 4.8 | 0.38 | 4.7 | 256 | 50 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9296 | 0.8783 | 0.9628 | 0.9833 | 0.9258 | 0.9258 (50) | 47.6 | 6.9 | 0.49 | 5.9 | 256 | 50 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9295 | 0.8780 | 0.9627 | 0.9833 | 0.9230 | 0.9253 (45) | 11.8 | 9.2 | 0.55 | 3.4 | 512 | 50 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9285 | 0.8762 | 0.9621 | 0.9830 | 0.9223 | 0.9223 (50) | 11.8 | 10.0 | 0.58 | 3.5 | 512 | 50 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9283 | 0.8760 | 0.9621 | 0.9830 | 0.9209 | 0.9209 (50) | 43.7 | 5.0 | 0.44 | 4.7 | 256 | 50 |
| unet_mha | unet | mha | 0.9282 | 0.8757 | 0.9620 | 0.9830 | 0.9265 | 0.9265 (50) | 43.7 | 4.4 | 0.38 | 4.7 | 256 | 50 |
| unet_kvt | unet | kvt-top64 | 0.9281 | 0.8756 | 0.9620 | 0.9830 | 0.9242 | 0.9242 (50) | 43.7 | 4.8 | 0.39 | 4.8 | 256 | 50 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9280 | 0.8754 | 0.9619 | 0.9829 | 0.9217 | 0.9217 (50) | 43.7 | 4.7 | 0.43 | 4.9 | 256 | 50 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9280 | 0.8753 | 0.9619 | 0.9829 | 0.9253 | 0.9253 (50) | 32.7 | 9.5 | 0.49 | 6.5 | 256 | 50 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9261 | 0.8722 | 0.9608 | 0.9824 | 0.9200 | 0.9200 (50) | 43.7 | 5.1 | 0.44 | 5.1 | 256 | 50 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9261 | 0.8721 | 0.9608 | 0.9825 | 0.9182 | 0.9182 (50) | 34.2 | 5.7 | 0.38 | 4.8 | 256 | 50 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9261 | 0.8721 | 0.9608 | 0.9825 | 0.9207 | 0.9207 (50) | 34.2 | 5.6 | 0.38 | 4.8 | 256 | 50 |
| unet | unet | none | 0.9259 | 0.8717 | 0.9607 | 0.9824 | 0.9205 | 0.9205 (50) | 31.0 | 3.9 | 0.35 | 4.4 | 256 | 50 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9259 | 0.8717 | 0.9607 | 0.9824 | 0.9221 | 0.9221 (50) | 32.7 | 11.6 | 0.50 | 6.6 | 256 | 50 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 0.9240 | 0.8686 | 0.9596 | 0.9819 | 0.9235 | 0.9235 (50) | 12.6 | 10.6 | 0.68 | 3.5 | 512 | 50 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 0.9237 | 0.8681 | 0.9595 | 0.9818 | 0.9188 | 0.9188 (50) | 28.7 | 7.5 | 0.46 | 5.6 | 256 | 50 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 0.9237 | 0.8681 | 0.9595 | 0.9818 | 0.9181 | 0.9181 (50) | 11.4 | 8.6 | 0.57 | 2.9 | 512 | 50 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 0.9231 | 0.8670 | 0.9591 | 0.9816 | 0.9222 | 0.9222 (50) | 12.6 | 12.1 | 0.73 | 17.2 | 512 | 50 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.9190 | 0.8600 | 0.9568 | 0.9806 | 0.9127 | 0.9127 (50) | 13.7 | 8.1 | 0.52 | 2.9 | 512 | 50 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 0.9183 | 0.8588 | 0.9564 | 0.9804 | 0.9118 | 0.9118 (50) | 12.6 | 12.1 | 0.72 | 3.5 | 512 | 50 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9181 | 0.8585 | 0.9563 | 0.9804 | 0.9072 | 0.9072 (50) | 34.2 | 5.4 | 0.40 | 4.9 | 256 | 50 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 0.9175 | 0.8576 | 0.9560 | 0.9802 | 0.9117 | 0.9117 (50) | 35.8 | 11.1 | 0.60 | 6.7 | 256 | 50 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 0.9169 | 0.8564 | 0.9556 | 0.9801 | 0.9100 | 0.9100 (50) | 20.4 | 17.0 | 0.39 | 2.9 | 256 | 50 |
| segformer_b2_cla | segformer-b2 | cla | 0.9163 | 0.8554 | 0.9553 | 0.9799 | 0.9115 | 0.9115 (50) | 20.4 | 16.9 | 0.39 | 2.9 | 256 | 50 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9162 | 0.8551 | 0.9552 | 0.9799 | 0.9077 | 0.9077 (50) | 34.2 | 5.0 | 0.38 | 4.7 | 256 | 50 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9148 | 0.8529 | 0.9544 | 0.9795 | 0.9149 | 0.9149 (50) | 20.4 | 16.1 | 0.37 | 2.8 | 256 | 50 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 0.9144 | 0.8520 | 0.9542 | 0.9795 | 0.9080 | 0.9091 (45) | 20.4 | 17.2 | 0.39 | 2.9 | 256 | 50 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9143 | 0.8519 | 0.9541 | 0.9794 | 0.9065 | 0.9065 (50) | 11.8 | 9.8 | 0.24 | 1.8 | 256 | 50 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9141 | 0.8516 | 0.9540 | 0.9794 | 0.9091 | 0.9091 (50) | 11.8 | 9.0 | 0.23 | 1.8 | 256 | 50 |
| unet_rep_none_lv1 | unet | rep-none | 0.9139 | 0.8513 | 0.9539 | 0.9793 | 0.9046 | 0.9046 (50) | 25.8 | 3.9 | 0.35 | 4.5 | 256 | 50 |
| segformer_b2_mha_s1 | segformer-b2 | mha | 0.9124 | 0.8487 | 0.9530 | 0.9789 | 0.9085 | 0.9096 (45) | 24.7 | 13.9 | 0.34 | 2.3 | 256 | 50 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9124 | 0.8487 | 0.9530 | 0.9789 | 0.9042 | 0.9042 (50) | 11.8 | 11.5 | 0.28 | 2.2 | 256 | 50 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9122 | 0.8484 | 0.9529 | 0.9789 | 0.9075 | 0.9075 (50) | 11.8 | 9.8 | 0.23 | 1.9 | 256 | 50 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9115 | 0.8472 | 0.9525 | 0.9787 | 0.9081 | 0.9081 (50) | 11.8 | 12.3 | 0.27 | 2.1 | 256 | 50 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9111 | 0.8465 | 0.9523 | 0.9787 | 0.9034 | 0.9034 (50) | 32.7 | 11.1 | 0.49 | 6.4 | 256 | 50 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9111 | 0.8464 | 0.9523 | 0.9787 | 0.9053 | 0.9053 (50) | 32.7 | 9.3 | 0.49 | 6.3 | 256 | 50 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 0.9108 | 0.8460 | 0.9521 | 0.9785 | 0.9054 | 0.9054 (50) | 21.9 | 18.0 | 0.43 | 2.9 | 256 | 50 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9107 | 0.8458 | 0.9521 | 0.9785 | 0.9111 | 0.9111 (50) | 11.8 | 10.0 | 0.25 | 1.9 | 256 | 50 |
| segformer_b2_flick_conv3_s1 | segformer-b2 | flick-conv3-r8 | 0.9106 | 0.8457 | 0.9520 | 0.9784 | 0.9074 | 0.9074 (50) | 21.9 | 22.6 | 0.46 | 5.0 | 256 | 50 |
| segformer_b1_cla | segformer-b1 | cla | 0.9105 | 0.8456 | 0.9520 | 0.9784 | 0.9067 | 0.9067 (50) | 11.8 | 9.3 | 0.23 | 1.8 | 256 | 50 |
| segformer_b2_flick_linear_s1 | segformer-b2 | flick-sector1 | 0.9104 | 0.8454 | 0.9519 | 0.9783 | 0.9125 | 0.9125 (50) | 21.9 | 17.9 | 0.43 | 2.9 | 256 | 50 |
| segformer_b2_flick_static3_s2 | segformer-b2 | flick-static3 | 0.9103 | 0.8451 | 0.9518 | 0.9784 | 0.9039 | 0.9040 (45) | 19.8 | 10.3 | 0.28 | 2.3 | 256 | 50 |
| segformer_b2_flick_static3_s1 | segformer-b2 | flick-static3 | 0.9102 | 0.8449 | 0.9518 | 0.9784 | 0.9062 | 0.9062 (50) | 19.8 | 10.4 | 0.28 | 2.3 | 256 | 50 |
| segformer_b2_mha_s2 | segformer-b2 | mha | 0.9098 | 0.8443 | 0.9515 | 0.9782 | 0.9045 | 0.9045 (50) | 24.7 | 14.1 | 0.34 | 2.3 | 256 | 50 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 0.9097 | 0.8441 | 0.9515 | 0.9782 | 0.9032 | 0.9058 (45) | 21.9 | 22.4 | 0.46 | 5.0 | 256 | 50 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9097 | 0.8441 | 0.9515 | 0.9782 | 0.9063 | 0.9063 (50) | 11.8 | 8.6 | 0.22 | 1.8 | 256 | 50 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 0.9096 | 0.8439 | 0.9514 | 0.9782 | 0.9071 | 0.9071 (50) | 19.8 | 10.4 | 0.28 | 2.3 | 256 | 50 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9096 | 0.8439 | 0.9514 | 0.9781 | 0.9076 | 0.9076 (50) | 11.8 | 11.8 | 0.27 | 1.9 | 256 | 50 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9094 | 0.8437 | 0.9513 | 0.9781 | 0.9068 | 0.9068 (50) | 16.4 | 9.7 | 0.23 | 1.8 | 256 | 50 |
| segformer_b2_flick_linear_s2 | segformer-b2 | flick-sector1 | 0.9094 | 0.8437 | 0.9513 | 0.9781 | 0.9024 | 0.9024 (50) | 21.9 | 17.8 | 0.43 | 2.9 | 256 | 50 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9091 | 0.8429 | 0.9511 | 0.9782 | 0.8995 | 0.8995 (50) | 32.7 | 8.6 | 0.46 | 6.2 | 256 | 50 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9089 | 0.8424 | 0.9510 | 0.9782 | 0.9055 | 0.9055 (50) | 32.7 | 7.2 | 0.44 | 5.7 | 256 | 50 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9081 | 0.8415 | 0.9506 | 0.9778 | 0.9050 | 0.9050 (50) | 11.8 | 12.7 | 0.29 | 2.0 | 256 | 50 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9074 | 0.8401 | 0.9502 | 0.9777 | 0.8982 | 0.8982 (50) | 32.7 | 9.0 | 0.47 | 6.3 | 256 | 50 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9070 | 0.8394 | 0.9499 | 0.9776 | 0.9017 | 0.9017 (50) | 32.7 | 8.8 | 0.47 | 6.3 | 256 | 50 |
| segformer_b2_flick_regional2_s1 | segformer-b2 | flick-sector2 | 0.9067 | 0.8391 | 0.9497 | 0.9773 | 0.9015 | 0.9015 (50) | 21.9 | 22.6 | 0.47 | 3.0 | 256 | 50 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 0.9066 | 0.8388 | 0.9497 | 0.9774 | 0.8989 | 0.9007 (45) | 21.9 | 22.3 | 0.48 | 3.0 | 256 | 50 |
| segformer_b2_mha | segformer-b2 | mha | 0.9059 | 0.8377 | 0.9493 | 0.9772 | 0.9014 | 0.9014 (50) | 24.7 | 14.2 | 0.34 | 2.3 | 256 | 50 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 0.9056 | 0.8373 | 0.9491 | 0.9771 | 0.9022 | 0.9022 (50) | 11.4 | 6.1 | 0.18 | 1.5 | 256 | 50 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9054 | 0.8367 | 0.9490 | 0.9771 | 0.8987 | 0.8987 (50) | 32.7 | 8.9 | 0.47 | 6.3 | 256 | 50 |
| segformer_b1_mha | segformer-b1 | mha | 0.9053 | 0.8367 | 0.9489 | 0.9770 | 0.9002 | 0.9009 (45) | 13.7 | 7.9 | 0.21 | 1.6 | 256 | 50 |
| segformer_b2_flick_conv3_s2 | segformer-b2 | flick-conv3-r8 | 0.9052 | 0.8366 | 0.9489 | 0.9769 | 0.8980 | 0.8980 (50) | 21.9 | 22.3 | 0.47 | 5.0 | 256 | 50 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9051 | 0.8361 | 0.9488 | 0.9770 | 0.8924 | 0.8924 (50) | 20.0 | 6.3 | 0.39 | 5.3 | 256 | 50 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 0.9044 | 0.8349 | 0.9484 | 0.9769 | 0.8966 | 0.8983 (45) | 35.8 | 11.4 | 0.55 | 6.5 | 256 | 50 |
| unet_512 | unet | none | 0.9043 | 0.8349 | 0.9483 | 0.9768 | 0.8952 | 0.8952 (50) | 31.0 | 9.3 | 1.35 | 12.1 | 512 | 50 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 0.9042 | 0.8348 | 0.9483 | 0.9767 | 0.8966 | 0.8974 (45) | 12.6 | 9.8 | 0.25 | 1.9 | 256 | 50 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 0.9015 | 0.8302 | 0.9467 | 0.9760 | 0.8943 | 0.8943 (50) | 12.6 | 12.0 | 0.27 | 4.7 | 256 | 50 |
| segformer_b2_flick_regional2_s2 | segformer-b2 | flick-sector2 | 0.9013 | 0.8299 | 0.9466 | 0.9759 | 0.8940 | 0.8940 (50) | 21.9 | 21.9 | 0.47 | 3.0 | 256 | 50 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 0.8998 | 0.8272 | 0.9457 | 0.9755 | 0.8959 | 0.8963 (45) | 35.8 | 9.5 | 0.52 | 6.4 | 256 | 50 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 0.8987 | 0.8255 | 0.9451 | 0.9752 | 0.8950 | 0.8950 (50) | 12.6 | 12.1 | 0.28 | 1.9 | 256 | 50 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.8984 | 0.8249 | 0.9449 | 0.9752 | 0.8956 | 0.8956 (50) | 3.2 | 8.7 | 0.47 | 1.5 | 256 | 50 |
| segformer_b0_mha | segformer-b0 | mha | 0.8984 | 0.8248 | 0.9449 | 0.9753 | 0.8948 | 0.8948 (50) | 3.7 | 7.8 | 0.20 | **1.0** | 256 | 50 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.8967 | 0.8219 | 0.9439 | 0.9748 | 0.8854 | 0.8854 (50) | 34.2 | 6.1 | 0.50 | 5.4 | 256 | 50 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.8967 | 0.8220 | 0.9439 | 0.9747 | 0.8943 | 0.8943 (50) | 3.2 | 8.2 | 0.41 | 6.2 | 256 | 50 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.8964 | 0.8212 | 0.9437 | 0.9748 | 0.8892 | 0.8892 (50) | 32.6 | 9.1 | 0.72 | 9.2 | 256 | 50 |
| segformer_b0_cla | segformer-b0 | cla | 0.8944 | 0.8180 | 0.9425 | 0.9741 | 0.8922 | 0.8922 (50) | 3.2 | 9.4 | 0.23 | 1.2 | 256 | 50 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.8924 | 0.8147 | 0.9414 | 0.9736 | 0.8879 | 0.8879 (50) | 3.2 | 8.7 | 0.22 | 1.2 | 256 | 50 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.8889 | 0.8088 | 0.9393 | 0.9726 | 0.8848 | 0.8848 (50) | 32.3 | 10.5 | 0.67 | 7.7 | 256 | 50 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.8841 | 0.8006 | 0.9364 | 0.9714 | 0.8716 | 0.8724 (45) | 32.3 | 12.8 | 0.66 | 9.3 | 256 | 50 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.8827 | 0.7982 | 0.9355 | 0.9710 | 0.8728 | 0.8728 (50) | 32.3 | 12.0 | 0.63 | 9.1 | 256 | 50 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.8742 | 0.7834 | 0.9304 | 0.9689 | 0.8659 | 0.8661 (45) | 32.3 | 71.3 | 3.91 | 18.5 | 512 | 50 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.8731 | 0.7821 | 0.9297 | 0.9683 | 0.8591 | 0.8591 (50) | 34.2 | 5.4 | 0.54 | 5.1 | 256 | 50 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8685 | 0.7738 | 0.9269 | 0.9673 | 0.8671 | 0.8671 (50) | 32.3 | 28.9 | 2.47 | 21.8 | 512 | 50 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8670 | 0.7719 | 0.9260 | 0.9664 | 0.8547 | 0.8547 (50) | 20.0 | 4.3 | 0.36 | 4.9 | 256 | 50 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.8528 | 0.7480 | 0.9171 | 0.9623 | 0.8400 | 0.8400 (50) | 32.6 | 8.7 | 1.95 | 7.8 | 256 | 50 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.7918 | 0.6469 | 0.8764 | 0.9432 | 0.7814 | 0.7814 (50) | 18.6 | 4.8 | 0.39 | 5.7 | 256 | 50 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7809 | 0.6292 | 0.8688 | 0.9395 | 0.7773 | 0.7773 (50) | 32.2 | 26.6 | 1.79 | 27.0 | 256 | 50 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7742 | 0.6184 | 0.8640 | 0.9371 | 0.7723 | 0.7723 (50) | 32.2 | 29.1 | 1.66 | 26.0 | 256 | 50 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7493 | 0.5768 | 0.8454 | 0.9293 | 0.7508 | 0.7508 (50) | 32.2 | 101.5 | 10.87 | 14.5 | 512 | 50 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6379 | 0.4010 | 0.7528 | 0.8844 | 0.6351 | 0.6351 (50) | 18.2 | 6.1 | 0.58 | 10.4 | 256 | 50 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | mDice | pix acc | val | best val (ep) | params (M) | ms/img | train h | peak GiB | px | epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pspnet_rep_cla_s2 | pspnet | rep-cla | **0.9793** | **0.9728** | 0.9895 | **0.9906** | 0.8937 | 0.8942 (75) | 28.8 | 8.0 | 0.27 | 3.3 | 256 | 80 |
| pspnet_s2 | pspnet | none | 0.9792 | 0.9727 | **0.9895** | 0.9905 | 0.8906 | 0.8906 (80) | 46.6 | 7.7 | 0.42 | 3.5 | 256 | 80 |
| pspnet_rep_mha_s2 | pspnet | rep-mha | 0.9791 | 0.9726 | 0.9894 | 0.9905 | 0.8938 | 0.8948 (25) | 28.8 | 7.5 | 0.26 | 3.0 | 256 | 80 |
| pspnet_mha | pspnet | mha | 0.9791 | 0.9726 | 0.9894 | 0.9905 | 0.9869 | 0.9882 (65) | 49.8 | 8.3 | 0.45 | 3.5 | 256 | 80 |
| pspnet_rep_flick_conv3_s2 | pspnet | rep-flick-conv3-r8 | 0.9791 | 0.9725 | 0.9894 | 0.9905 | 0.8894 | 0.8905 (65) | 29.3 | 9.2 | 0.30 | 4.0 | 256 | 80 |
| deeplabv3plus | deeplabv3plus | none | 0.9790 | 0.9725 | 0.9894 | 0.9904 | 0.9877 | 0.9877 (80) | 40.3 | 7.8 | 0.20 | 2.1 | 256 | 80 |
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | 0.9789 | 0.9724 | 0.9894 | 0.9904 | 0.9888 | 0.9893 (60) | 26.4 | 7.6 | 0.20 | 1.9 | 256 | 80 |
| pspnet_cla | pspnet | cla | 0.9789 | 0.9723 | 0.9893 | 0.9904 | 0.9890 | 0.9890 (80) | 49.8 | 8.4 | 0.45 | 3.5 | 256 | 80 |
| pspnet | pspnet | none | 0.9789 | 0.9723 | 0.9893 | 0.9904 | 0.9872 | 0.9872 (70) | 46.6 | 7.7 | 0.42 | 3.5 | 256 | 80 |
| pspnet_rep_mha_s1 | pspnet | rep-mha | 0.9788 | 0.9722 | 0.9893 | 0.9904 | 0.9872 | 0.9873 (75) | 28.8 | 7.5 | 0.26 | 3.0 | 256 | 80 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 0.9788 | 0.9722 | 0.9893 | 0.9903 | 0.9880 | 0.9897 (60) | 26.5 | 9.2 | 0.22 | 1.9 | 256 | 80 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9788 | 0.9721 | 0.9893 | 0.9903 | 0.9860 | 0.9891 (50) | 28.8 | 7.6 | 0.26 | 3.0 | 256 | 80 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 0.9786 | 0.9719 | 0.9892 | 0.9903 | 0.9883 | 0.9896 (60) | 26.5 | 8.6 | 0.21 | 1.9 | 256 | 80 |
| pspnet_rep_flick_regional2_s2 | pspnet | rep-flick-sector2 | 0.9786 | 0.9719 | 0.9891 | 0.9902 | 0.8896 | 0.8915 (60) | 29.3 | 9.4 | 0.30 | 3.4 | 256 | 80 |
| pspnet_rep_flick_linear_s2 | pspnet | rep-flick-sector1 | 0.9785 | 0.9719 | 0.9891 | 0.9902 | 0.8916 | 0.8923 (60) | 29.3 | 9.1 | 0.29 | 3.3 | 256 | 80 |
| pspnet_rep_flick_static3_s1 | pspnet | rep-flick-static3 | 0.9785 | 0.9718 | 0.9891 | 0.9902 | 0.9860 | 0.9861 (50) | 28.3 | 8.2 | 0.27 | 3.0 | 256 | 80 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9785 | 0.9718 | 0.9891 | 0.9902 | 0.9888 | 0.9899 (50) | 26.4 | 8.0 | 0.20 | 1.9 | 256 | 80 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9785 | 0.9718 | 0.9891 | 0.9902 | 0.9868 | 0.9870 (75) | 41.1 | 8.3 | 0.22 | 2.1 | 256 | 80 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9785 | 0.9717 | 0.9891 | 0.9902 | 0.9901 | 0.9903 (60) | 28.8 | 8.0 | 0.27 | 3.3 | 256 | 80 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 0.9785 | 0.9717 | 0.9891 | 0.9902 | 0.9886 | 0.9887 (60) | 29.3 | 9.2 | 0.30 | 4.0 | 256 | 80 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 0.9784 | 0.9717 | 0.9891 | 0.9902 | 0.9875 | 0.9875 (80) | 28.8 | 8.1 | 0.27 | 3.3 | 256 | 80 |
| pspnet_s1 | pspnet | none | 0.9784 | 0.9717 | 0.9891 | 0.9902 | 0.9856 | 0.9857 (65) | 46.6 | 7.6 | 0.42 | 3.5 | 256 | 80 |
| pspnet_rep_flick_static3_s2 | pspnet | rep-flick-static3 | 0.9783 | 0.9716 | 0.9890 | 0.9901 | 0.8901 | 0.8909 (60) | 28.3 | 8.2 | 0.27 | 3.0 | 256 | 80 |
| pspnet_rep_flick_linear_s1 | pspnet | rep-flick-sector1 | 0.9783 | 0.9715 | 0.9890 | 0.9901 | 0.9858 | 0.9859 (75) | 29.3 | 9.0 | 0.29 | 3.3 | 256 | 80 |
| pspnet_rep_flick_regional2_s1 | pspnet | rep-flick-sector2 | 0.9783 | 0.9715 | 0.9890 | 0.9901 | 0.9859 | 0.9860 (70) | 29.3 | 9.2 | 0.30 | 3.4 | 256 | 80 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 0.9782 | 0.9714 | 0.9890 | 0.9901 | 0.9891 | 0.9891 (75) | 29.3 | 9.3 | 0.30 | 3.4 | 256 | 80 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9781 | 0.9712 | 0.9889 | 0.9900 | 0.9885 | 0.9891 (70) | 26.4 | 8.5 | 0.21 | 1.9 | 256 | 80 |
| pspnet_rep_flick_conv3_s1 | pspnet | rep-flick-conv3-r8 | 0.9780 | 0.9711 | 0.9889 | 0.9900 | 0.9860 | 0.9860 (80) | 29.3 | 9.3 | 0.30 | 4.0 | 256 | 80 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 0.9780 | 0.9711 | 0.9888 | 0.9900 | 0.9881 | 0.9886 (60) | 26.5 | 9.3 | 0.22 | 1.9 | 256 | 80 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 0.9779 | 0.9710 | 0.9888 | 0.9899 | 0.9882 | 0.9884 (50) | 28.3 | 8.1 | 0.27 | 3.0 | 256 | 80 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 0.9779 | 0.9710 | 0.9888 | 0.9899 | 0.9894 | 0.9894 (80) | 29.3 | 9.0 | 0.29 | 3.3 | 256 | 80 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9778 | 0.9709 | 0.9888 | 0.9899 | 0.9884 | 0.9886 (75) | 26.4 | 8.4 | 0.22 | 2.0 | 256 | 80 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9778 | 0.9708 | 0.9887 | 0.9899 | 0.9884 | 0.9884 (80) | 25.9 | 6.9 | 0.18 | 1.8 | 256 | 80 |
| pspnet_rep_none | pspnet | rep-none | 0.9776 | 0.9706 | 0.9887 | 0.9898 | 0.9866 | 0.9869 (75) | 26.7 | 6.5 | 0.23 | 2.7 | 256 | 80 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9773 | 0.9702 | 0.9885 | 0.9896 | 0.9872 | 0.9881 (65) | 41.1 | 8.0 | 0.22 | 2.1 | 256 | 80 |
| fcn8s | fcn8s | none | 0.9771 | 0.9700 | 0.9884 | 0.9896 | 0.9846 | 0.9846 (80) | 33.0 | 6.4 | 0.17 | 1.5 | 256 | 80 |
| segnet | segnet | none | 0.9750 | 0.9673 | 0.9873 | 0.9886 | 0.9804 | 0.9805 (75) | 29.4 | **3.9** | 0.31 | 3.6 | 256 | 80 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9537 | 0.9395 | 0.9762 | 0.9785 | 0.9592 | 0.9592 (80) | 47.6 | 7.3 | 0.48 | 6.3 | 256 | 80 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9536 | 0.9393 | 0.9762 | 0.9785 | 0.9628 | 0.9628 (80) | 47.6 | 7.5 | 0.48 | 6.4 | 256 | 80 |
| unet_mhla | unet | mhla | 0.9525 | 0.9380 | 0.9756 | 0.9780 | 0.9634 | 0.9652 (75) | 43.7 | 4.8 | 0.38 | 4.8 | 256 | 80 |
| unet_cla | unet | cla | 0.9517 | 0.9370 | 0.9752 | 0.9776 | 0.9633 | 0.9633 (80) | 43.7 | 4.8 | 0.38 | 4.8 | 256 | 80 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9510 | 0.9360 | 0.9748 | 0.9773 | 0.9541 | 0.9555 (70) | 47.6 | 6.8 | 0.48 | 5.9 | 256 | 80 |
| unet_flick_linear | unet | flick-sector1 | 0.9509 | 0.9359 | 0.9748 | 0.9772 | 0.9612 | 0.9612 (80) | 44.7 | 5.1 | 0.38 | 4.8 | 256 | 80 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 0.9507 | 0.9357 | 0.9747 | 0.9772 | 0.9585 | 0.9585 (80) | 44.7 | 5.5 | 0.41 | 4.9 | 256 | 80 |
| unet_flick_regional2 | unet | flick-sector2 | 0.9486 | 0.9329 | 0.9735 | 0.9761 | 0.9534 | 0.9544 (75) | 44.7 | 5.5 | 0.39 | 4.8 | 256 | 80 |
| unet_flick_static3 | unet | flick-static3 | 0.9480 | 0.9321 | 0.9732 | 0.9758 | 0.9584 | 0.9592 (75) | 42.2 | 4.8 | 0.38 | 4.7 | 256 | 80 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9474 | 0.9313 | 0.9729 | 0.9756 | 0.9554 | 0.9579 (70) | 11.8 | 9.7 | 0.56 | 3.4 | 512 | 80 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9471 | 0.9311 | 0.9727 | 0.9753 | 0.9530 | 0.9530 (80) | 32.7 | 9.5 | 0.48 | 6.5 | 256 | 80 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9459 | 0.9293 | 0.9721 | 0.9749 | 0.9541 | 0.9541 (80) | 34.2 | 5.7 | 0.38 | 4.8 | 256 | 80 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9458 | 0.9294 | 0.9721 | 0.9748 | 0.9551 | 0.9562 (75) | 11.8 | 9.7 | 0.57 | 3.5 | 512 | 80 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9458 | 0.9293 | 0.9721 | 0.9748 | 0.9593 | 0.9593 (80) | 34.2 | 5.5 | 0.38 | 4.8 | 256 | 80 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9452 | 0.9287 | 0.9717 | 0.9744 | 0.9547 | 0.9547 (80) | 32.7 | 11.9 | 0.50 | 6.6 | 256 | 80 |
| unet_mha | unet | mha | 0.9445 | 0.9277 | 0.9714 | 0.9741 | 0.9532 | 0.9532 (80) | 43.7 | 4.5 | 0.37 | 4.7 | 256 | 80 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 0.9435 | 0.9263 | 0.9709 | 0.9737 | 0.9528 | 0.9528 (80) | 28.7 | 7.5 | 0.45 | 5.6 | 256 | 80 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9432 | 0.9260 | 0.9707 | 0.9735 | 0.9499 | 0.9499 (80) | 43.7 | 5.2 | 0.43 | 5.1 | 256 | 80 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 0.9430 | 0.9255 | 0.9706 | 0.9735 | 0.9538 | 0.9538 (80) | 11.4 | 8.8 | 0.56 | 2.9 | 512 | 80 |
| unet | unet | none | 0.9427 | 0.9253 | 0.9704 | 0.9733 | 0.9498 | 0.9511 (75) | 31.0 | 4.0 | 0.34 | 4.4 | 256 | 80 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 0.9423 | 0.9250 | 0.9702 | 0.9731 | 0.9528 | 0.9545 (75) | 20.4 | 17.0 | 0.38 | 2.9 | 256 | 80 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9420 | 0.9245 | 0.9701 | 0.9730 | 0.9452 | 0.9459 (70) | 43.7 | 5.0 | 0.43 | 4.7 | 256 | 80 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9420 | 0.9244 | 0.9700 | 0.9729 | 0.9473 | 0.9473 (80) | 43.7 | 5.0 | 0.43 | 4.9 | 256 | 80 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 0.9418 | 0.9241 | 0.9699 | 0.9729 | 0.8558 | 0.8558 (80) | 20.4 | 17.1 | 0.39 | 2.9 | 256 | 80 |
| unet_kvt | unet | kvt-top64 | 0.9415 | 0.9239 | 0.9698 | 0.9727 | 0.9534 | 0.9534 (80) | 43.7 | 4.9 | 0.39 | 4.8 | 256 | 80 |
| segformer_b2_cla | segformer-b2 | cla | 0.9413 | 0.9235 | 0.9697 | 0.9726 | 0.9419 | 0.9447 (75) | 20.4 | 17.0 | 0.38 | 2.9 | 256 | 80 |
| segformer_b2_mha_s2 | segformer-b2 | mha | 0.9412 | 0.9234 | 0.9696 | 0.9726 | 0.8514 | 0.8552 (70) | 24.7 | 14.3 | 0.34 | 2.3 | 256 | 80 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 0.9406 | 0.9229 | 0.9693 | 0.9722 | 0.9468 | 0.9495 (75) | 35.8 | 11.4 | 0.59 | 6.7 | 256 | 80 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9406 | 0.9227 | 0.9693 | 0.9723 | 0.9411 | 0.9419 (75) | 20.4 | 16.2 | 0.36 | 2.8 | 256 | 80 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 0.9406 | 0.9226 | 0.9693 | 0.9723 | 0.9541 | 0.9542 (75) | 12.6 | 12.2 | 0.71 | 17.2 | 512 | 80 |
| segformer_b2_mha_s1 | segformer-b2 | mha | 0.9399 | 0.9218 | 0.9689 | 0.9719 | 0.9510 | 0.9510 (80) | 24.7 | 14.3 | 0.33 | 2.3 | 256 | 80 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9384 | 0.9198 | 0.9681 | 0.9712 | 0.9486 | 0.9486 (80) | 16.4 | 9.6 | 0.23 | 1.8 | 256 | 80 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9382 | 0.9196 | 0.9680 | 0.9711 | 0.9384 | 0.9398 (75) | 11.8 | 11.3 | 0.33 | 1.8 | 256 | 80 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9381 | 0.9194 | 0.9680 | 0.9711 | 0.9442 | 0.9452 (70) | 11.8 | 10.0 | 0.27 | 1.9 | 256 | 80 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9380 | 0.9193 | 0.9679 | 0.9710 | 0.9472 | 0.9472 (80) | 11.8 | 8.8 | 0.22 | 1.8 | 256 | 80 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.9373 | 0.9184 | 0.9675 | 0.9706 | 0.9469 | 0.9469 (80) | 13.7 | 8.5 | 0.51 | 2.9 | 512 | 80 |
| segformer_b2_mha | segformer-b2 | mha | 0.9367 | 0.9176 | 0.9672 | 0.9703 | 0.9479 | 0.9479 (80) | 24.7 | 13.8 | 0.34 | 2.3 | 256 | 80 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.9360 | 0.9167 | 0.9668 | 0.9700 | 0.9495 | 0.9495 (80) | 32.6 | 9.1 | 0.71 | 9.2 | 256 | 80 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 0.9359 | 0.9166 | 0.9668 | 0.9700 | 0.9384 | 0.9422 (75) | 12.6 | 12.2 | 0.72 | 3.5 | 512 | 80 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 0.9358 | 0.9164 | 0.9667 | 0.9700 | 0.9409 | 0.9420 (75) | 12.6 | 10.8 | 0.66 | 3.5 | 512 | 80 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9353 | 0.9159 | 0.9664 | 0.9696 | 0.9426 | 0.9426 (80) | 11.8 | 10.3 | 0.29 | 1.8 | 256 | 80 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 0.9349 | 0.9152 | 0.9662 | 0.9695 | 0.9437 | 0.9437 (80) | 19.8 | 10.4 | 0.27 | 2.3 | 256 | 80 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9348 | 0.9153 | 0.9662 | 0.9694 | 0.9443 | 0.9443 (80) | 20.0 | 6.3 | 0.39 | 5.3 | 256 | 80 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9346 | 0.9149 | 0.9661 | 0.9693 | 0.9367 | 0.9385 (75) | 11.8 | 12.8 | 0.28 | 2.0 | 256 | 80 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9345 | 0.9149 | 0.9661 | 0.9693 | 0.9417 | 0.9436 (65) | 11.8 | 9.9 | 0.23 | 1.9 | 256 | 80 |
| segformer_b1_mha | segformer-b1 | mha | 0.9343 | 0.9146 | 0.9659 | 0.9692 | 0.9407 | 0.9407 (80) | 13.7 | 8.0 | 0.21 | 1.6 | 256 | 80 |
| segformer_b1_cla | segformer-b1 | cla | 0.9339 | 0.9142 | 0.9657 | 0.9690 | 0.9424 | 0.9424 (80) | 11.8 | 9.4 | 0.23 | 1.8 | 256 | 80 |
| segformer_b2_flick_linear_s1 | segformer-b2 | flick-sector1 | 0.9335 | 0.9135 | 0.9655 | 0.9688 | 0.9365 | 0.9401 (75) | 21.9 | 17.7 | 0.42 | 2.9 | 256 | 80 |
| segformer_b2_flick_conv3_s2 | segformer-b2 | flick-conv3-r8 | 0.9334 | 0.9135 | 0.9655 | 0.9687 | 0.8441 | 0.8472 (70) | 21.9 | 22.4 | 0.47 | 5.0 | 256 | 80 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9332 | 0.9130 | 0.9653 | 0.9687 | 0.9401 | 0.9401 (80) | 34.2 | 5.1 | 0.37 | 4.7 | 256 | 80 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9331 | 0.9131 | 0.9653 | 0.9686 | 0.9412 | 0.9412 (80) | 34.2 | 5.5 | 0.39 | 4.9 | 256 | 80 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9324 | 0.9122 | 0.9649 | 0.9683 | 0.9462 | 0.9462 (80) | 32.7 | 7.2 | 0.44 | 5.7 | 256 | 80 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9323 | 0.9121 | 0.9648 | 0.9682 | 0.9346 | 0.9346 (80) | 11.8 | 13.6 | 0.37 | 1.9 | 256 | 80 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9318 | 0.9113 | 0.9646 | 0.9679 | 0.9407 | 0.9407 (80) | 32.7 | 9.0 | 0.46 | 6.3 | 256 | 80 |
| segformer_b2_flick_static3_s2 | segformer-b2 | flick-static3 | 0.9316 | 0.9112 | 0.9645 | 0.9679 | 0.8481 | 0.8493 (70) | 19.8 | 10.2 | 0.28 | 2.3 | 256 | 80 |
| segformer_b2_flick_static3_s1 | segformer-b2 | flick-static3 | 0.9316 | 0.9111 | 0.9645 | 0.9679 | 0.9356 | 0.9356 (80) | 19.8 | 10.7 | 0.29 | 2.3 | 256 | 80 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9315 | 0.9111 | 0.9644 | 0.9678 | 0.9407 | 0.9407 (80) | 32.7 | 9.4 | 0.49 | 6.3 | 256 | 80 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9315 | 0.9112 | 0.9644 | 0.9678 | 0.9409 | 0.9414 (75) | 11.8 | 13.2 | 0.38 | 2.2 | 256 | 80 |
| unet_rep_none_lv1 | unet | rep-none | 0.9315 | 0.9111 | 0.9644 | 0.9678 | 0.9379 | 0.9379 (80) | 25.8 | 4.0 | 0.35 | 4.5 | 256 | 80 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 0.9312 | 0.9106 | 0.9642 | 0.9676 | 0.9376 | 0.9386 (70) | 21.9 | 18.1 | 0.42 | 2.9 | 256 | 80 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9309 | 0.9102 | 0.9641 | 0.9675 | 0.9415 | 0.9415 (80) | 11.8 | 13.5 | 0.36 | 2.1 | 256 | 80 |
| segformer_b2_flick_conv3_s1 | segformer-b2 | flick-conv3-r8 | 0.9306 | 0.9098 | 0.9639 | 0.9674 | 0.9377 | 0.9405 (75) | 21.9 | 22.4 | 0.46 | 5.0 | 256 | 80 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 0.9305 | 0.9097 | 0.9639 | 0.9674 | 0.9420 | 0.9420 (80) | 11.4 | 6.3 | 0.18 | 1.5 | 256 | 80 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 0.9305 | 0.9097 | 0.9639 | 0.9673 | 0.9375 | 0.9375 (80) | 21.9 | 22.8 | 0.46 | 5.0 | 256 | 80 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9298 | 0.9088 | 0.9635 | 0.9670 | 0.9408 | 0.9408 (80) | 32.7 | 8.9 | 0.46 | 6.3 | 256 | 80 |
| segformer_b2_flick_linear_s2 | segformer-b2 | flick-sector1 | 0.9297 | 0.9088 | 0.9635 | 0.9669 | 0.8428 | 0.8461 (70) | 21.9 | 18.1 | 0.43 | 2.9 | 256 | 80 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9292 | 0.9082 | 0.9632 | 0.9667 | 0.9393 | 0.9393 (80) | 32.7 | 8.7 | 0.46 | 6.3 | 256 | 80 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9290 | 0.9078 | 0.9631 | 0.9666 | 0.9415 | 0.9415 (80) | 32.7 | 8.6 | 0.45 | 6.2 | 256 | 80 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 0.9282 | 0.9069 | 0.9626 | 0.9662 | 0.9353 | 0.9353 (80) | 35.8 | 11.4 | 0.55 | 6.5 | 256 | 80 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9279 | 0.9064 | 0.9625 | 0.9661 | 0.9421 | 0.9421 (80) | 32.7 | 11.0 | 0.48 | 6.4 | 256 | 80 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.9277 | 0.9061 | 0.9624 | 0.9659 | 0.9338 | 0.9338 (80) | 34.2 | 6.2 | 0.52 | 5.4 | 256 | 80 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 0.9275 | 0.9061 | 0.9623 | 0.9658 | 0.9348 | 0.9384 (75) | 35.8 | 9.5 | 0.51 | 6.4 | 256 | 80 |
| segformer_b2_flick_regional2_s1 | segformer-b2 | flick-sector2 | 0.9268 | 0.9049 | 0.9619 | 0.9655 | 0.9358 | 0.9358 (80) | 21.9 | 24.3 | 0.46 | 3.0 | 256 | 80 |
| unet_512 | unet | none | 0.9248 | 0.9024 | 0.9608 | 0.9645 | 0.9342 | 0.9342 (80) | 31.0 | 9.2 | 1.32 | 12.1 | 512 | 80 |
| segformer_b0_mha | segformer-b0 | mha | 0.9246 | 0.9023 | 0.9607 | 0.9644 | 0.9286 | 0.9304 (75) | 3.7 | 7.8 | 0.20 | **1.0** | 256 | 80 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 0.9238 | 0.9014 | 0.9602 | 0.9639 | 0.9238 | 0.9266 (70) | 21.9 | 22.6 | 0.46 | 3.0 | 256 | 80 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.9236 | 0.9011 | 0.9602 | 0.9639 | 0.9276 | 0.9276 (80) | 3.2 | 8.4 | 0.40 | 6.2 | 256 | 80 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 0.9235 | 0.9010 | 0.9601 | 0.9638 | 0.9360 | 0.9365 (75) | 12.6 | 11.9 | 0.26 | 4.7 | 256 | 80 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 0.9235 | 0.9009 | 0.9601 | 0.9638 | 0.9298 | 0.9298 (80) | 12.6 | 9.8 | 0.25 | 1.9 | 256 | 80 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.9225 | 0.8995 | 0.9595 | 0.9633 | 0.9354 | 0.9354 (80) | 32.3 | 10.6 | 0.66 | 7.7 | 256 | 80 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 0.9216 | 0.8985 | 0.9591 | 0.9629 | 0.9290 | 0.9290 (80) | 12.6 | 12.0 | 0.27 | 1.9 | 256 | 80 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.9213 | 0.8980 | 0.9589 | 0.9628 | 0.9339 | 0.9339 (80) | 3.2 | 8.7 | 0.45 | 1.5 | 256 | 80 |
| segformer_b2_flick_regional2_s2 | segformer-b2 | flick-sector2 | 0.9206 | 0.8973 | 0.9585 | 0.9623 | 0.8389 | 0.8389 (80) | 21.9 | 22.7 | 0.47 | 3.0 | 256 | 80 |
| segformer_b0_cla | segformer-b0 | cla | 0.9205 | 0.8971 | 0.9585 | 0.9623 | 0.9275 | 0.9294 (75) | 3.2 | 9.6 | 0.23 | 1.2 | 256 | 80 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.9179 | 0.8939 | 0.9570 | 0.9610 | 0.9253 | 0.9271 (75) | 3.2 | 8.9 | 0.22 | 1.2 | 256 | 80 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.9175 | 0.8931 | 0.9568 | 0.9608 | 0.9299 | 0.9299 (80) | 32.3 | 12.9 | 0.64 | 9.3 | 256 | 80 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.9155 | 0.8907 | 0.9557 | 0.9598 | 0.9190 | 0.9190 (80) | 34.2 | 5.6 | 0.53 | 5.1 | 256 | 80 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.9147 | 0.8898 | 0.9553 | 0.9594 | 0.9357 | 0.9357 (80) | 32.3 | 12.2 | 0.62 | 9.1 | 256 | 80 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.9095 | 0.8833 | 0.9524 | 0.9567 | 0.9142 | 0.9142 (80) | 32.6 | 8.7 | 2.07 | 7.8 | 256 | 80 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.9075 | 0.8798 | 0.9513 | 0.9561 | 0.9212 | 0.9212 (80) | 32.3 | 71.3 | 3.83 | 18.5 | 512 | 80 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8943 | 0.8645 | 0.9439 | 0.9489 | 0.8974 | 0.8974 (80) | 20.0 | 4.5 | 0.35 | 4.9 | 256 | 80 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8827 | 0.8486 | 0.9373 | 0.9432 | 0.8944 | 0.8944 (80) | 32.3 | 28.9 | 2.42 | 21.8 | 512 | 80 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.8339 | 0.7888 | 0.9088 | 0.9166 | 0.8387 | 0.8387 (80) | 32.2 | 29.0 | 1.63 | 26.0 | 256 | 80 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.8313 | 0.7895 | 0.9073 | 0.9140 | 0.8300 | 0.8306 (65) | 18.6 | 4.8 | 0.38 | 5.7 | 256 | 80 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.8210 | 0.7729 | 0.9009 | 0.9094 | 0.8308 | 0.8308 (80) | 32.2 | 26.7 | 1.76 | 27.0 | 256 | 80 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7152 | 0.6439 | 0.8319 | 0.8460 | 0.6951 | 0.6951 (80) | 32.2 | 101.5 | 10.69 | 14.5 | 512 | 80 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6725 | 0.6110 | 0.8026 | 0.8124 | 0.6651 | 0.6651 (80) | 18.2 | 6.1 | 0.57 | 10.4 | 256 | 80 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | mDice | pix acc | val | best val (ep) | params (M) | ms/img | train h | peak GiB | px | epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pspnet_rep_mha_s1 | pspnet | rep-mha | **0.7609** | - | **0.8547** | **0.9451** | 0.6851 | 0.6947 (80) | 28.8 | 7.6 | 0.14 | 3.2 | 256 | 100 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.7608 | - | 0.8535 | 0.9439 | 0.7499 | 0.7506 (95) | 41.2 | 8.7 | 0.12 | 2.2 | 256 | 100 |
| deeplabv3plus | deeplabv3plus | none | 0.7588 | - | 0.8528 | 0.9445 | 0.7377 | 0.7436 (75) | 40.4 | 7.8 | 0.11 | 2.1 | 256 | 100 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.7568 | - | 0.8511 | 0.9441 | 0.7311 | 0.7453 (80) | 26.4 | 8.5 | 0.11 | 2.0 | 256 | 100 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.7565 | - | 0.8506 | 0.9427 | 0.7507 | 0.7552 (65) | 41.2 | 8.4 | 0.11 | 2.2 | 256 | 100 |
| pspnet_rep_cla | pspnet | rep-cla | 0.7556 | - | 0.8500 | 0.9432 | 0.7308 | 0.7622 (65) | 28.8 | 8.1 | 0.14 | 3.4 | 256 | 100 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 0.7550 | - | 0.8493 | 0.9437 | 0.7291 | 0.7398 (75) | 26.5 | 8.7 | 0.11 | 2.0 | 256 | 100 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 0.7528 | - | 0.8484 | 0.9431 | 0.7065 | 0.7346 (55) | 29.3 | 9.1 | 0.15 | 3.5 | 256 | 100 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.7526 | - | 0.8491 | 0.9435 | 0.7356 | 0.7413 (60) | 26.4 | 8.2 | 0.11 | 1.9 | 256 | 100 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.7524 | - | 0.8484 | 0.9432 | 0.7442 | 0.7442 (100) | 26.4 | 8.6 | 0.12 | 2.0 | 256 | 100 |
| pspnet_rep_flick_linear_s1 | pspnet | rep-flick-sector1 | 0.7522 | - | 0.8485 | 0.9430 | 0.6424 | 0.6829 (40) | 29.3 | 9.2 | 0.15 | 3.5 | 256 | 100 |
| pspnet_rep_mha | pspnet | rep-mha | 0.7511 | - | 0.8470 | 0.9428 | 0.7323 | 0.7593 (70) | 28.8 | 7.5 | 0.14 | 3.2 | 256 | 100 |
| pspnet_mha | pspnet | mha | 0.7500 | - | 0.8465 | 0.9425 | 0.7092 | 0.7303 (50) | 49.8 | 8.5 | 0.23 | 3.5 | 256 | 100 |
| pspnet_cla | pspnet | cla | 0.7497 | - | 0.8457 | 0.9418 | 0.7101 | 0.7149 (50) | 49.8 | 8.5 | 0.24 | 3.6 | 256 | 100 |
| pspnet_rep_cla_s2 | pspnet | rep-cla | 0.7495 | - | 0.8465 | 0.9419 | 0.7359 | 0.7431 (90) | 28.8 | 9.5 | 0.16 | 3.4 | 256 | 100 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 0.7483 | - | 0.8464 | 0.9427 | 0.6686 | 0.6921 (75) | 28.8 | 8.1 | 0.14 | 3.4 | 256 | 100 |
| pspnet_s1 | pspnet | none | 0.7479 | - | 0.8442 | 0.9421 | 0.7004 | 0.7059 (90) | 46.6 | 7.8 | 0.22 | 3.5 | 256 | 100 |
| pspnet_rep_flick_linear_s2 | pspnet | rep-flick-sector1 | 0.7479 | - | 0.8450 | 0.9408 | 0.7259 | 0.7363 (45) | 29.3 | 9.2 | 0.15 | 3.5 | 256 | 100 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 0.7477 | - | 0.8437 | 0.9422 | 0.7382 | 0.7551 (40) | 26.5 | 9.6 | 0.11 | 2.0 | 256 | 100 |
| pspnet_rep_mha_s2 | pspnet | rep-mha | 0.7469 | - | 0.8456 | 0.9418 | 0.7437 | 0.7511 (60) | 28.8 | 8.4 | 0.15 | 3.2 | 256 | 100 |
| pspnet_s2 | pspnet | none | 0.7468 | - | 0.8450 | 0.9421 | 0.6914 | 0.7289 (40) | 46.6 | 8.7 | 0.23 | 3.5 | 256 | 100 |
| pspnet_rep_flick_conv3_s1 | pspnet | rep-flick-conv3-r8 | 0.7461 | - | 0.8439 | 0.9408 | 0.6441 | 0.6655 (65) | 29.3 | 9.7 | 0.16 | 4.0 | 256 | 100 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 0.7459 | - | 0.8439 | 0.9422 | 0.7190 | 0.7230 (45) | 26.5 | 9.2 | 0.11 | 2.0 | 256 | 100 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 0.7453 | - | 0.8427 | 0.9417 | 0.7065 | 0.7253 (60) | 29.3 | 9.8 | 0.16 | 4.0 | 256 | 100 |
| pspnet_rep_flick_regional2_s2 | pspnet | rep-flick-sector2 | 0.7447 | - | 0.8425 | 0.9410 | 0.7244 | 0.7335 (60) | 29.3 | 9.4 | 0.16 | 3.5 | 256 | 100 |
| pspnet_rep_flick_conv3_s2 | pspnet | rep-flick-conv3-r8 | 0.7420 | - | 0.8408 | 0.9395 | 0.7360 | 0.7360 (100) | 29.3 | 9.6 | 0.16 | 4.0 | 256 | 100 |
| pspnet_rep_flick_regional2_s1 | pspnet | rep-flick-sector2 | 0.7400 | - | 0.8393 | 0.9399 | 0.6359 | 0.6509 (45) | 29.3 | 9.3 | 0.16 | 3.5 | 256 | 100 |
| pspnet | pspnet | none | 0.7346 | - | 0.8347 | 0.9398 | 0.6939 | 0.7036 (50) | 46.6 | 7.7 | 0.22 | 3.5 | 256 | 100 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 0.7333 | - | 0.8350 | 0.9391 | 0.6949 | 0.7097 (55) | 29.3 | 9.3 | 0.16 | 3.5 | 256 | 100 |
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | 0.7315 | - | 0.8328 | 0.9386 | 0.7077 | 0.7120 (85) | 26.4 | 7.6 | 0.10 | 1.9 | 256 | 100 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 0.7072 | - | 0.8166 | 0.9329 | 0.6726 | 0.6797 (60) | 28.3 | 8.4 | 0.14 | 3.1 | 256 | 100 |
| pspnet_rep_flick_static3_s1 | pspnet | rep-flick-static3 | 0.7066 | - | 0.8151 | 0.9334 | 0.6491 | 0.6507 (60) | 28.3 | 8.4 | 0.14 | 3.1 | 256 | 100 |
| fcn8s | fcn8s | none | 0.7042 | - | 0.8138 | 0.9320 | 0.6679 | 0.6719 (75) | 33.0 | 6.2 | 0.09 | 1.7 | 256 | 100 |
| pspnet_rep_flick_static3_s2 | pspnet | rep-flick-static3 | 0.7008 | - | 0.8127 | 0.9315 | 0.6920 | 0.6976 (45) | 28.3 | 8.4 | 0.14 | 3.1 | 256 | 100 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.6924 | - | 0.8062 | 0.9298 | 0.6608 | 0.6693 (45) | 25.9 | 7.0 | 0.10 | 1.9 | 256 | 100 |
| pspnet_rep_none | pspnet | rep-none | 0.6763 | - | 0.7941 | 0.9263 | 0.6480 | 0.6528 (55) | 26.7 | 6.5 | 0.12 | 2.9 | 256 | 100 |
| segnet | segnet | none | 0.6279 | - | 0.7570 | 0.9161 | 0.5907 | 0.5917 (80) | 29.5 | **3.9** | 0.16 | 3.6 | 256 | 100 |
| segformer_b2_flick_static3_s2 | segformer-b2 | flick-static3 | 0.2871 | - | 0.4190 | 0.7999 | 0.3216 | 0.3216 (100) | 19.8 | 10.6 | 0.14 | 2.4 | 256 | 100 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 0.2767 | - | 0.4070 | 0.7932 | 0.2568 | 0.2594 (90) | 11.4 | 8.8 | 0.30 | 3.2 | 512 | 100 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.2697 | - | 0.3996 | 0.7840 | 0.2481 | 0.2535 (95) | 11.8 | 10.1 | 0.31 | 3.8 | 512 | 100 |
| segformer_b2_flick_static3_s1 | segformer-b2 | flick-static3 | 0.2690 | - | 0.3983 | 0.7898 | 0.2808 | 0.2874 (90) | 19.8 | 10.6 | 0.14 | 2.4 | 256 | 100 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 0.2675 | - | 0.3977 | 0.7848 | 0.3138 | 0.3159 (85) | 20.4 | 17.8 | 0.24 | 3.0 | 256 | 100 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.2665 | - | 0.3977 | 0.7805 | 0.2835 | 0.2840 (95) | 11.8 | 9.8 | 0.29 | 3.7 | 512 | 100 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 0.2634 | - | 0.3911 | 0.7900 | 0.2477 | 0.2518 (95) | 19.8 | 10.8 | 0.14 | 2.4 | 256 | 100 |
| segformer_b2_cla | segformer-b2 | cla | 0.2590 | - | 0.3872 | 0.7813 | 0.2622 | 0.2622 (100) | 20.4 | 17.1 | 0.20 | 3.0 | 256 | 100 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 0.2589 | - | 0.3848 | 0.7861 | 0.2511 | 0.2511 (100) | 11.4 | 6.2 | 0.09 | 1.7 | 256 | 100 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.2586 | - | 0.3875 | 0.7808 | 0.2440 | 0.2440 (100) | 11.8 | 10.4 | 0.13 | 2.1 | 256 | 100 |
| segformer_b2_mha_s2 | segformer-b2 | mha | 0.2556 | - | 0.3816 | 0.7789 | 0.2966 | 0.2966 (100) | 24.7 | 15.5 | 0.19 | 2.5 | 256 | 100 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 0.2555 | - | 0.3826 | 0.7778 | 0.2443 | 0.2443 (100) | 20.4 | 17.3 | 0.20 | 3.0 | 256 | 100 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.2545 | - | 0.3801 | 0.7814 | 0.2840 | 0.2935 (95) | 20.4 | 16.3 | 0.19 | 3.0 | 256 | 100 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.2529 | - | 0.3788 | 0.7799 | 0.2696 | 0.2696 (100) | 11.8 | 13.1 | 0.15 | 2.1 | 256 | 100 |
| segformer_b2_mha_s1 | segformer-b2 | mha | 0.2499 | - | 0.3751 | 0.7800 | 0.2429 | 0.2471 (90) | 24.7 | 14.4 | 0.18 | 2.5 | 256 | 100 |
| segformer_b1_cla | segformer-b1 | cla | 0.2487 | - | 0.3743 | 0.7754 | 0.2518 | 0.2518 (100) | 11.8 | 9.7 | 0.12 | 2.0 | 256 | 100 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.2468 | - | 0.3709 | 0.7773 | 0.2411 | 0.2411 (100) | 11.8 | 10.1 | 0.13 | 2.0 | 256 | 100 |
| segformer_b2_mha | segformer-b2 | mha | 0.2436 | - | 0.3663 | 0.7738 | 0.2148 | 0.2196 (80) | 24.7 | 14.4 | 0.17 | 2.5 | 256 | 100 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 0.2419 | - | 0.3635 | 0.7690 | 0.2264 | 0.2318 (95) | 12.6 | 12.4 | 0.37 | 17.4 | 512 | 100 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.2414 | - | 0.3654 | 0.7740 | 0.2273 | 0.2273 (100) | 11.8 | 9.4 | 0.12 | 1.9 | 256 | 100 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.2407 | - | 0.3627 | 0.7743 | 0.2133 | 0.2133 (100) | 13.7 | 8.5 | 0.28 | 3.2 | 512 | 100 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.2403 | - | 0.3620 | 0.7735 | 0.2450 | 0.2450 (100) | 11.8 | 10.0 | 0.12 | 2.0 | 256 | 100 |
| segformer_b1_mha | segformer-b1 | mha | 0.2401 | - | 0.3603 | 0.7750 | 0.2055 | 0.2139 (75) | 13.7 | 8.2 | 0.11 | 1.7 | 256 | 100 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.2338 | - | 0.3545 | 0.7707 | 0.2416 | 0.2416 (100) | 11.8 | 12.5 | 0.14 | 2.1 | 256 | 100 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.2306 | - | 0.3495 | 0.7683 | 0.2469 | 0.2489 (95) | 11.8 | 12.2 | 0.14 | 2.2 | 256 | 100 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.2300 | - | 0.3503 | 0.7679 | 0.2357 | 0.2357 (100) | 16.4 | 10.0 | 0.12 | 1.9 | 256 | 100 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.2299 | - | 0.3485 | 0.7671 | 0.2280 | 0.2280 (100) | 11.8 | 8.8 | 0.11 | 2.0 | 256 | 100 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.2296 | - | 0.3474 | 0.7695 | 0.2215 | 0.2388 (85) | 11.8 | 12.0 | 0.14 | 2.4 | 256 | 100 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 0.2294 | - | 0.3490 | 0.7664 | 0.2246 | 0.2246 (100) | 21.9 | 23.4 | 0.24 | 3.1 | 256 | 100 |
| segformer_b2_flick_linear_s1 | segformer-b2 | flick-sector1 | 0.2274 | - | 0.3453 | 0.7686 | 0.2055 | 0.2055 (100) | 21.9 | 18.6 | 0.22 | 3.1 | 256 | 100 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.2202 | - | 0.3324 | 0.7693 | 0.1984 | 0.1984 (100) | 3.3 | 9.0 | 0.12 | 1.3 | 256 | 100 |
| segformer_b2_flick_regional2_s1 | segformer-b2 | flick-sector2 | 0.2163 | - | 0.3319 | 0.7642 | 0.1936 | 0.1936 (100) | 21.9 | 23.2 | 0.24 | 3.1 | 256 | 100 |
| segformer_b0_cla | segformer-b0 | cla | 0.2150 | - | 0.3289 | 0.7642 | 0.1902 | 0.1902 (100) | 3.3 | 9.4 | 0.12 | 1.3 | 256 | 100 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 0.2144 | - | 0.3282 | 0.7624 | 0.2079 | 0.2079 (100) | 21.9 | 18.4 | 0.22 | 3.1 | 256 | 100 |
| segformer_b2_flick_conv3_s1 | segformer-b2 | flick-conv3-r8 | 0.2130 | - | 0.3265 | 0.7603 | 0.2042 | 0.2042 (100) | 21.9 | 22.8 | 0.24 | 5.1 | 256 | 100 |
| segformer_b0_mha | segformer-b0 | mha | 0.2117 | - | 0.3221 | 0.7608 | 0.1864 | 0.1898 (90) | 3.7 | 7.6 | 0.11 | **1.1** | 256 | 100 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 0.2107 | - | 0.3243 | 0.7534 | 0.1993 | 0.2138 (95) | 12.6 | 11.0 | 0.35 | 3.8 | 512 | 100 |
| segformer_b2_flick_linear_s2 | segformer-b2 | flick-sector1 | 0.2106 | - | 0.3236 | 0.7526 | 0.2503 | 0.2503 (100) | 21.9 | 18.3 | 0.22 | 3.1 | 256 | 100 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.2102 | - | 0.3194 | 0.7593 | 0.1707 | 0.1773 (90) | 3.2 | 9.0 | 0.27 | 1.6 | 256 | 100 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 0.2098 | - | 0.3219 | 0.7607 | 0.1888 | 0.1888 (100) | 21.9 | 23.2 | 0.24 | 5.1 | 256 | 100 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 0.2085 | - | 0.3178 | 0.7615 | 0.1900 | 0.1900 (100) | 12.6 | 12.5 | 0.38 | 3.8 | 512 | 100 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 0.2047 | - | 0.3148 | 0.7575 | 0.2031 | 0.2031 (100) | 12.6 | 12.4 | 0.14 | 4.7 | 256 | 100 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.2036 | - | 0.3106 | 0.7579 | 0.1771 | 0.1807 (80) | 3.3 | 8.7 | 0.21 | 6.3 | 256 | 100 |
| segformer_b2_flick_conv3_s2 | segformer-b2 | flick-conv3-r8 | 0.2011 | - | 0.3111 | 0.7520 | 0.2441 | 0.2441 (100) | 21.9 | 22.7 | 0.23 | 5.1 | 256 | 100 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.1966 | - | 0.2868 | 0.7919 | 0.1844 | 0.1844 (100) | 47.6 | 7.4 | 0.24 | 6.3 | 256 | 100 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 0.1961 | - | 0.3037 | 0.7492 | 0.1828 | 0.1828 (100) | 12.6 | 12.3 | 0.14 | 2.0 | 256 | 100 |
| unet_cla_lv3 | unet | cla-lv3 | 0.1944 | - | 0.2844 | 0.7896 | 0.1949 | 0.1954 (95) | 47.6 | 7.7 | 0.25 | 6.4 | 256 | 100 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 0.1940 | - | 0.3005 | 0.7499 | 0.1909 | 0.1909 (100) | 12.6 | 10.0 | 0.13 | 2.0 | 256 | 100 |
| unet_mhla | unet | mhla | 0.1934 | - | 0.2808 | 0.7877 | 0.1810 | 0.1822 (95) | 43.7 | 5.0 | 0.19 | 4.8 | 256 | 100 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 0.1877 | - | 0.2782 | 0.7773 | 0.1868 | 0.1868 (100) | 35.8 | 11.4 | 0.30 | 6.8 | 256 | 100 |
| segformer_b2_flick_regional2_s2 | segformer-b2 | flick-sector2 | 0.1815 | - | 0.2803 | 0.7509 | 0.1990 | 0.1990 (100) | 21.9 | 23.0 | 0.24 | 3.1 | 256 | 100 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.1775 | - | 0.2671 | 0.7672 | 0.1795 | 0.1795 (100) | 32.3 | 13.0 | 0.33 | 9.4 | 256 | 100 |
| unet_mha_lv3 | unet | mha-lv3 | 0.1764 | - | 0.2607 | 0.7839 | 0.1696 | 0.1794 (85) | 47.6 | 7.3 | 0.25 | 5.9 | 256 | 100 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.1746 | - | 0.2551 | 0.7841 | 0.1803 | 0.1803 (100) | 34.2 | 5.9 | 0.19 | 4.9 | 256 | 100 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.1735 | - | 0.2614 | 0.7647 | 0.1645 | 0.1645 (100) | 32.3 | 12.2 | 0.31 | 9.2 | 256 | 100 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.1701 | - | 0.2514 | 0.7734 | 0.1691 | 0.1724 (95) | 32.7 | 9.4 | 0.24 | 6.4 | 256 | 100 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.1663 | - | 0.2470 | 0.7764 | 0.1650 | 0.1675 (95) | 32.7 | 9.7 | 0.24 | 6.5 | 256 | 100 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.1652 | - | 0.2433 | 0.7692 | 0.1681 | 0.1692 (95) | 20.0 | 6.2 | 0.20 | 5.3 | 256 | 100 |
| unet_flick_linear | unet | flick-sector1 | 0.1624 | - | 0.2362 | 0.7835 | 0.1764 | 0.1797 (95) | 44.7 | 5.4 | 0.20 | 4.8 | 256 | 100 |
| unet_rep_none_lv1 | unet | rep-none | 0.1612 | - | 0.2353 | 0.7810 | 0.1676 | 0.1676 (100) | 25.8 | 4.1 | 0.18 | 4.5 | 256 | 100 |
| unet_flick_static3 | unet | flick-static3 | 0.1586 | - | 0.2257 | 0.7884 | 0.1602 | 0.1678 (95) | 42.2 | 5.0 | 0.19 | 4.7 | 256 | 100 |
| unet_flick_regional2 | unet | flick-sector2 | 0.1568 | - | 0.2275 | 0.7826 | 0.1581 | 0.1640 (95) | 44.7 | 5.7 | 0.20 | 4.8 | 256 | 100 |
| unet | unet | none | 0.1554 | - | 0.2245 | 0.7867 | 0.1647 | 0.1691 (95) | 31.0 | 4.1 | 0.18 | 4.5 | 256 | 100 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.1543 | - | 0.2314 | 0.7609 | 0.1382 | 0.1447 (95) | 32.3 | 10.6 | 0.34 | 7.7 | 256 | 100 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.1536 | - | 0.2278 | 0.7733 | 0.1586 | 0.1586 (100) | 32.7 | 9.1 | 0.24 | 6.4 | 256 | 100 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 0.1528 | - | 0.2204 | 0.7828 | 0.1613 | 0.1613 (100) | 44.7 | 5.8 | 0.21 | 4.9 | 256 | 100 |
| unet_cla | unet | cla | 0.1487 | - | 0.2173 | 0.7789 | 0.1600 | 0.1612 (95) | 43.7 | 5.1 | 0.20 | 4.8 | 256 | 100 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.1459 | - | 0.2103 | 0.7824 | 0.1389 | 0.1389 (100) | 34.2 | 5.8 | 0.19 | 4.9 | 256 | 100 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.1428 | - | 0.2134 | 0.7663 | 0.1561 | 0.1577 (95) | 32.7 | 9.0 | 0.24 | 6.4 | 256 | 100 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.1420 | - | 0.2103 | 0.7687 | 0.1425 | 0.1425 (100) | 32.7 | 9.6 | 0.25 | 6.4 | 256 | 100 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 0.1370 | - | 0.2000 | 0.7655 | 0.1208 | 0.1252 (90) | 35.8 | 11.7 | 0.28 | 6.5 | 256 | 100 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 0.1338 | - | 0.1969 | 0.7630 | 0.1265 | 0.1285 (90) | 35.8 | 9.8 | 0.26 | 6.4 | 256 | 100 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.1336 | - | 0.1998 | 0.7664 | 0.1408 | 0.1408 (100) | 20.0 | 4.5 | 0.18 | 4.9 | 256 | 100 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 0.1325 | - | 0.1933 | 0.7678 | 0.1140 | 0.1142 (95) | 28.7 | 7.3 | 0.23 | 5.6 | 256 | 100 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.1295 | - | 0.1893 | 0.7706 | 0.1270 | 0.1307 (90) | 32.7 | 12.0 | 0.25 | 6.6 | 256 | 100 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.1291 | - | 0.1969 | 0.7463 | 0.1387 | 0.1387 (100) | 32.3 | 29.1 | 1.22 | 21.9 | 512 | 100 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.1285 | - | 0.1885 | 0.7670 | 0.1230 | 0.1238 (95) | 43.7 | 5.6 | 0.23 | 4.7 | 256 | 100 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.1285 | - | 0.1882 | 0.7676 | 0.1204 | 0.1204 (100) | 32.7 | 11.4 | 0.25 | 6.5 | 256 | 100 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.1276 | - | 0.1860 | 0.7712 | 0.1230 | 0.1230 (100) | 43.7 | 5.4 | 0.23 | 5.1 | 256 | 100 |
| unet_mha | unet | mha | 0.1250 | - | 0.1818 | 0.7641 | 0.1097 | 0.1107 (85) | 43.7 | 4.7 | 0.19 | 4.7 | 256 | 100 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.1243 | - | 0.1854 | 0.7616 | 0.1238 | 0.1276 (95) | 32.7 | 8.6 | 0.23 | 6.3 | 256 | 100 |
| unet_convnn | unet | convnn-k9-depthwise | 0.1241 | - | 0.1817 | 0.7677 | 0.1187 | 0.1189 (95) | 43.7 | 5.1 | 0.22 | 5.0 | 256 | 100 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.1227 | - | 0.1818 | 0.7602 | 0.1162 | 0.1162 (100) | 32.7 | 9.4 | 0.36 | 9.3 | 256 | 100 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.1174 | - | 0.1725 | 0.7638 | 0.1107 | 0.1107 (100) | 34.2 | 5.2 | 0.19 | 4.7 | 256 | 100 |
| unet_kvt | unet | kvt-top64 | 0.1173 | - | 0.1695 | 0.7679 | 0.0970 | 0.0994 (90) | 43.7 | 5.1 | 0.20 | 4.8 | 256 | 100 |
| unet_512 | unet | none | 0.1136 | - | 0.1633 | 0.7717 | 0.1024 | 0.1025 (90) | 31.0 | 9.1 | 0.67 | 12.1 | 512 | 100 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.1042 | - | 0.1550 | 0.7531 | 0.0950 | 0.0950 (100) | 32.7 | 7.3 | 0.22 | 5.7 | 256 | 100 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.1009 | - | 0.1490 | 0.7500 | 0.1065 | 0.1065 (100) | 32.6 | 9.0 | 0.91 | 7.8 | 256 | 100 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.1009 | - | 0.1488 | 0.7528 | 0.0880 | 0.0916 (85) | 34.2 | 5.9 | 0.27 | 5.2 | 256 | 100 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.0959 | - | 0.1493 | 0.7203 | 0.0877 | 0.0940 (80) | 32.2 | 29.1 | 0.81 | 26.1 | 256 | 100 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.0953 | - | 0.1394 | 0.7523 | 0.0818 | 0.0818 (100) | 34.2 | 5.7 | 0.20 | 4.9 | 256 | 100 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.0927 | - | 0.1432 | 0.7190 | 0.0926 | 0.1050 (80) | 32.2 | 26.9 | 0.88 | 27.0 | 256 | 100 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.0892 | - | 0.1304 | 0.7483 | 0.0877 | 0.0885 (90) | 34.2 | 6.4 | 0.27 | 5.4 | 256 | 100 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.0881 | - | 0.1310 | 0.7353 | 0.0925 | 0.0941 (90) | 32.3 | 71.6 | 1.92 | 18.6 | 512 | 100 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.0878 | - | 0.1361 | 0.7221 | 0.0924 | 0.0924 (100) | 32.2 | 101.6 | 5.31 | 14.6 | 512 | 100 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.0756 | - | 0.1090 | 0.7466 | 0.0755 | 0.0773 (95) | 18.6 | 5.0 | 0.19 | 5.8 | 256 | 100 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.0388 | - | 0.0475 | 0.7346 | 0.0389 | 0.0394 (40) | 18.2 | 6.1 | 0.29 | 10.4 | 256 | 100 |

## 4. Convolutions replaced by attention (`--attn-mode replace`)

U-Net: mIoU by the attention in the replaced stages (rows) and how many of the lowest-resolution levels were replaced (columns). `none` = the same stages without spatial mixing.

### CUB-200-2011

Plain unet (no attention): mIoU 0.9259

| attention | lv1 (1/16) | lv2 (+1/8) | lv3 (+1/4) | lv5 (all) |
|---|---|---|---|---|
| none | 0.9139 | 0.8670 | 0.7918 | 0.6379 |
| mha | 0.9162 | 0.9089 | **0.8889** | - |
| mhla | 0.9261 | **0.9091** | 0.8827 | 0.7742 |
| cla | **0.9261** | 0.9074 | 0.8841 | **0.7809** |
| kvt | 0.9181 | 0.8964 | - | - |
| convnn | 0.8731 | 0.8528 | - | - |
| convnn-sampled | 0.8967 | - | - | - |

Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:

| model | original | none | mha | cla | convnn |
|---|---|---|---|---|---|
| deeplabv3plus | **0.9516** | **0.9517** | **0.9523** | **0.9521** | **0.9517** |
| pspnet | 0.9476 | 0.9467 | 0.9470 | 0.9470 | - |

### Oxford-IIIT Pet

Plain unet (no attention): mIoU 0.9427

| attention | lv1 (1/16) | lv2 (+1/8) | lv3 (+1/4) | lv5 (all) |
|---|---|---|---|---|
| none | 0.9315 | 0.8943 | 0.8313 | 0.6725 |
| mha | 0.9332 | 0.9324 | **0.9225** | - |
| mhla | 0.9458 | 0.9290 | 0.9147 | **0.8339** |
| cla | **0.9459** | 0.9318 | 0.9175 | 0.8210 |
| kvt | 0.9331 | **0.9360** | - | - |
| convnn | 0.9155 | 0.9095 | - | - |
| convnn-sampled | 0.9277 | - | - | - |

Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:

| model | original | none | mha | cla | convnn |
|---|---|---|---|---|---|
| deeplabv3plus | **0.9790** | **0.9778** | 0.9785 | 0.9781 | **0.9778** |
| pspnet | 0.9789 | 0.9776 | **0.9788** | **0.9785** | - |

### Pascal VOC 2012 (val)

Plain unet (no attention): mIoU 0.1554

| attention | lv1 (1/16) | lv2 (+1/8) | lv3 (+1/4) | lv5 (all) |
|---|---|---|---|---|
| none | 0.1612 | 0.1336 | 0.0756 | 0.0388 |
| mha | 0.1174 | 0.1042 | 0.1543 | - |
| mhla | 0.1459 | 0.1243 | 0.1735 | **0.0959** |
| cla | **0.1746** | **0.1701** | **0.1775** | 0.0927 |
| kvt | 0.0953 | 0.1227 | - | - |
| convnn | 0.1009 | 0.1009 | - | - |
| convnn-sampled | 0.0892 | - | - | - |

Context module (ASPP / pyramid pooling) replaced by an attention stage; `original` = unchanged:

| model | original | none | mha | cla | convnn |
|---|---|---|---|---|---|
| deeplabv3plus | **0.7588** | **0.6924** | **0.7526** | **0.7568** | **0.7524** |
| pspnet | 0.7346 | 0.6763 | 0.7511 | 0.7556 | - |

## 5. Attention added after the convolutions (`--attn-mode insert`)

U-Net: attention after the bottleneck (lv1) and after the decoder stages down to the given level.

### CUB-200-2011

Plain unet (no attention): mIoU 0.9259

| attention | lv1 (1/16) | lv3 (+1/4) |
|---|---|---|
| mha | 0.9282 | 0.9296 |
| mhla | 0.9328 | 0.9326 |
| cla | **0.9335** | **0.9327** |
| kvt | 0.9281 | - |
| convnn | 0.9280 | - |
| convnn-sampled | 0.9261 | - |
| convnn-fast | 0.9283 | - |

Models with pretrained backbones (`none` = the original model):

| model | none | mha | cla |
|---|---|---|---|
| deeplabv3plus | **0.9516** | **0.9513** | **0.9508** |
| fcn8s | 0.9427 | - | - |
| pspnet | 0.9476 | 0.9482 | 0.9484 |
| segnet | 0.9514 | - | - |

### Oxford-IIIT Pet

Plain unet (no attention): mIoU 0.9427

| attention | lv1 (1/16) | lv3 (+1/4) |
|---|---|---|
| mha | 0.9445 | 0.9510 |
| mhla | **0.9525** | **0.9537** |
| cla | 0.9517 | 0.9536 |
| kvt | 0.9415 | - |
| convnn | 0.9420 | - |
| convnn-sampled | 0.9432 | - |
| convnn-fast | 0.9420 | - |

Models with pretrained backbones (`none` = the original model):

| model | none | mha | cla |
|---|---|---|---|
| deeplabv3plus | **0.9790** | 0.9773 | 0.9785 |
| fcn8s | 0.9771 | - | - |
| pspnet | 0.9789 | **0.9791** | **0.9789** |
| segnet | 0.9750 | - | - |

### Pascal VOC 2012 (val)

Plain unet (no attention): mIoU 0.1554

| attention | lv1 (1/16) | lv3 (+1/4) |
|---|---|---|
| mha | 0.1250 | 0.1764 |
| mhla | **0.1934** | **0.1966** |
| cla | 0.1487 | 0.1944 |
| kvt | 0.1173 | - |
| convnn | 0.1241 | - |
| convnn-sampled | 0.1276 | - |
| convnn-fast | 0.1285 | - |

Models with pretrained backbones (`none` = the original model):

| model | none | mha | cla |
|---|---|---|---|
| deeplabv3plus | **0.7588** | **0.7565** | **0.7608** |
| fcn8s | 0.7042 | - | - |
| pspnet | 0.7346 | 0.7500 | 0.7497 |
| segnet | 0.6279 | - | - |

## 6. SegFormer

`mha` = SegFormer's reduced (sr ratio) attention; mhla / cla attend everywhere.

### CUB-200-2011

| variant | mha | mhla | cla | kvt | convnn |
|---|---|---|---|---|---|
| segformer-b0 | 0.8984 | 0.8924 | 0.8944 | **0.8967** | **0.8984** |
| segformer-b1 | 0.9053 | 0.9097 | 0.9105 | - | - |
| segformer-b2 | **0.9059** | **0.9148** | **0.9163** | - | - |

### Oxford-IIIT Pet

| variant | mha | mhla | cla | kvt | convnn |
|---|---|---|---|---|---|
| segformer-b0 | 0.9246 | 0.9179 | 0.9205 | **0.9236** | **0.9213** |
| segformer-b1 | 0.9343 | 0.9380 | 0.9339 | - | - |
| segformer-b2 | **0.9367** | **0.9406** | **0.9413** | - | - |

### Pascal VOC 2012 (val)

| variant | mha | mhla | cla | kvt | convnn |
|---|---|---|---|---|---|
| segformer-b0 | 0.2117 | 0.2202 | 0.2150 | **0.2036** | **0.2102** |
| segformer-b1 | 0.2401 | 0.2299 | 0.2487 | - | - |
| segformer-b2 | **0.2436** | **0.2545** | **0.2590** | - | - |

## 7. CLA variants

Every CLA run, grouped by model and placement; options in the attention tag.

### CUB-200-2011

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | peak GiB |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 256 | 0.9508 | 0.9147 | 41.1 | 8.2 | 2.1 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.9521 | 0.9169 | 26.4 | 8.4 | 1.9 |
| pspnet_cla | pspnet | cla | 256 | 0.9484 | 0.9104 | 49.8 | 8.3 | 3.5 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 256 | 0.9473 | 0.9086 | 28.8 | 8.0 | 3.3 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.9470 | 0.9080 | 28.8 | 8.0 | 3.3 |
| pspnet_rep_cla_s2 | pspnet | rep-cla | 256 | 0.9467 | 0.9075 | 28.8 | 7.9 | 3.3 |
| segformer_b0_cla | segformer-b0 | cla | 256 | 0.8944 | 0.8180 | 3.2 | 9.4 | 1.2 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 256 | 0.9143 | 0.8519 | 11.8 | 9.8 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 256 | 0.9141 | 0.8516 | 11.8 | 9.0 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 256 | 0.9124 | 0.8487 | 11.8 | 11.5 | 2.2 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 256 | 0.9122 | 0.8484 | 11.8 | 9.8 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 256 | 0.9115 | 0.8472 | 11.8 | 12.3 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 256 | 0.9107 | 0.8458 | 11.8 | 10.0 | 1.9 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.9105 | 0.8456 | 11.8 | 9.3 | 1.8 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 256 | 0.9096 | 0.8439 | 11.8 | 11.8 | 1.9 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 256 | 0.9094 | 0.8437 | 16.4 | 9.7 | 1.8 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 256 | 0.9081 | 0.8415 | 11.8 | 12.7 | 2.0 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.9285 | 0.8762 | 11.8 | 10.0 | 3.5 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 256 | 0.9169 | 0.8564 | 20.4 | 17.0 | 2.9 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.9163 | 0.8554 | 20.4 | 16.9 | 2.9 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 256 | 0.9144 | 0.8520 | 20.4 | 17.2 | 2.9 |
| unet_cla | unet | cla | 256 | 0.9335 | 0.8849 | 43.7 | 4.8 | 4.8 |
| unet_cla_lv3 | unet | cla-lv3 | 256 | 0.9327 | 0.8836 | 47.6 | 7.4 | 6.4 |
| unet_rep_cla_lv1 | unet | rep-cla | 256 | 0.9261 | 0.8721 | 34.2 | 5.7 | 4.8 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 256 | 0.9280 | 0.8753 | 32.7 | 9.5 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 256 | 0.9259 | 0.8717 | 32.7 | 11.6 | 6.6 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 256 | 0.9111 | 0.8465 | 32.7 | 11.1 | 6.4 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 256 | 0.9111 | 0.8464 | 32.7 | 9.3 | 6.3 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.9074 | 0.8401 | 32.7 | 9.0 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 256 | 0.9070 | 0.8394 | 32.7 | 8.8 | 6.3 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 256 | 0.9054 | 0.8367 | 32.7 | 8.9 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 256 | 0.9051 | 0.8361 | 20.0 | 6.3 | 5.3 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 256 | 0.8841 | 0.8006 | 32.3 | 12.8 | 9.3 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 512 | 0.8685 | 0.7738 | 32.3 | 28.9 | 21.8 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 256 | 0.7809 | 0.6292 | 32.2 | 26.6 | 27.0 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 512 | 0.7493 | 0.5768 | 32.2 | 101.5 | 14.5 |

### Oxford-IIIT Pet

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | peak GiB |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 256 | 0.9785 | 0.9718 | 41.1 | 8.3 | 2.1 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.9781 | 0.9712 | 26.4 | 8.5 | 1.9 |
| pspnet_cla | pspnet | cla | 256 | 0.9789 | 0.9723 | 49.8 | 8.4 | 3.5 |
| pspnet_rep_cla_s2 | pspnet | rep-cla | 256 | 0.9793 | 0.9728 | 28.8 | 8.0 | 3.3 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.9785 | 0.9717 | 28.8 | 8.0 | 3.3 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 256 | 0.9784 | 0.9717 | 28.8 | 8.1 | 3.3 |
| segformer_b0_cla | segformer-b0 | cla | 256 | 0.9205 | 0.8971 | 3.2 | 9.6 | 1.2 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 256 | 0.9384 | 0.9198 | 16.4 | 9.6 | 1.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 256 | 0.9382 | 0.9196 | 11.8 | 11.3 | 1.8 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 256 | 0.9381 | 0.9194 | 11.8 | 10.0 | 1.9 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 256 | 0.9353 | 0.9159 | 11.8 | 10.3 | 1.8 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 256 | 0.9346 | 0.9149 | 11.8 | 12.8 | 2.0 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 256 | 0.9345 | 0.9149 | 11.8 | 9.9 | 1.9 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.9339 | 0.9142 | 11.8 | 9.4 | 1.8 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 256 | 0.9323 | 0.9121 | 11.8 | 13.6 | 1.9 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 256 | 0.9315 | 0.9112 | 11.8 | 13.2 | 2.2 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 256 | 0.9309 | 0.9102 | 11.8 | 13.5 | 2.1 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.9458 | 0.9294 | 11.8 | 9.7 | 3.5 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 256 | 0.9423 | 0.9250 | 20.4 | 17.0 | 2.9 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 256 | 0.9418 | 0.9241 | 20.4 | 17.1 | 2.9 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.9413 | 0.9235 | 20.4 | 17.0 | 2.9 |
| unet_cla | unet | cla | 256 | 0.9517 | 0.9370 | 43.7 | 4.8 | 4.8 |
| unet_cla_lv3 | unet | cla-lv3 | 256 | 0.9536 | 0.9393 | 47.6 | 7.5 | 6.4 |
| unet_rep_cla_lv1 | unet | rep-cla | 256 | 0.9459 | 0.9293 | 34.2 | 5.7 | 4.8 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 256 | 0.9471 | 0.9311 | 32.7 | 9.5 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 256 | 0.9452 | 0.9287 | 32.7 | 11.9 | 6.6 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 256 | 0.9348 | 0.9153 | 20.0 | 6.3 | 5.3 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.9318 | 0.9113 | 32.7 | 9.0 | 6.3 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 256 | 0.9315 | 0.9111 | 32.7 | 9.4 | 6.3 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 256 | 0.9298 | 0.9088 | 32.7 | 8.9 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 256 | 0.9292 | 0.9082 | 32.7 | 8.7 | 6.3 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 256 | 0.9279 | 0.9064 | 32.7 | 11.0 | 6.4 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 256 | 0.9175 | 0.8931 | 32.3 | 12.9 | 9.3 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 512 | 0.8827 | 0.8486 | 32.3 | 28.9 | 21.8 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 256 | 0.8210 | 0.7729 | 32.2 | 26.7 | 27.0 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 512 | 0.7152 | 0.6439 | 32.2 | 101.5 | 14.5 |

### Pascal VOC 2012 (val)

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | peak GiB |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_cla | deeplabv3plus | cla | 256 | 0.7608 | - | 41.2 | 8.7 | 2.2 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.7568 | - | 26.4 | 8.5 | 2.0 |
| pspnet_cla | pspnet | cla | 256 | 0.7497 | - | 49.8 | 8.5 | 3.6 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.7556 | - | 28.8 | 8.1 | 3.4 |
| pspnet_rep_cla_s2 | pspnet | rep-cla | 256 | 0.7495 | - | 28.8 | 9.5 | 3.4 |
| pspnet_rep_cla_s1 | pspnet | rep-cla | 256 | 0.7483 | - | 28.8 | 8.1 | 3.4 |
| segformer_b0_cla | segformer-b0 | cla | 256 | 0.2150 | - | 3.3 | 9.4 | 1.3 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 256 | 0.2586 | - | 11.8 | 10.4 | 2.1 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 256 | 0.2529 | - | 11.8 | 13.1 | 2.1 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.2487 | - | 11.8 | 9.7 | 2.0 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 256 | 0.2468 | - | 11.8 | 10.1 | 2.0 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 256 | 0.2414 | - | 11.8 | 9.4 | 1.9 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 256 | 0.2403 | - | 11.8 | 10.0 | 2.0 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 256 | 0.2338 | - | 11.8 | 12.5 | 2.1 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 256 | 0.2306 | - | 11.8 | 12.2 | 2.2 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 256 | 0.2300 | - | 16.4 | 10.0 | 1.9 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 256 | 0.2296 | - | 11.8 | 12.0 | 2.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.2697 | - | 11.8 | 10.1 | 3.8 |
| segformer_b2_cla_s2 | segformer-b2 | cla | 256 | 0.2675 | - | 20.4 | 17.8 | 3.0 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.2590 | - | 20.4 | 17.1 | 3.0 |
| segformer_b2_cla_s1 | segformer-b2 | cla | 256 | 0.2555 | - | 20.4 | 17.3 | 3.0 |
| unet_cla | unet | cla | 256 | 0.1487 | - | 43.7 | 5.1 | 4.8 |
| unet_cla_lv3 | unet | cla-lv3 | 256 | 0.1944 | - | 47.6 | 7.7 | 6.4 |
| unet_rep_cla_lv1 | unet | rep-cla | 256 | 0.1746 | - | 34.2 | 5.9 | 4.9 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.1701 | - | 32.7 | 9.4 | 6.4 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 256 | 0.1663 | - | 32.7 | 9.7 | 6.5 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 256 | 0.1652 | - | 20.0 | 6.2 | 5.3 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 256 | 0.1536 | - | 32.7 | 9.1 | 6.4 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 256 | 0.1428 | - | 32.7 | 9.0 | 6.4 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 256 | 0.1420 | - | 32.7 | 9.6 | 6.4 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 256 | 0.1295 | - | 32.7 | 12.0 | 6.6 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 256 | 0.1285 | - | 32.7 | 11.4 | 6.5 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 256 | 0.1775 | - | 32.3 | 13.0 | 9.4 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 512 | 0.1291 | - | 32.3 | 29.1 | 21.9 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 256 | 0.0927 | - | 32.2 | 26.9 | 27.0 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 512 | 0.0878 | - | 32.2 | 101.6 | 14.6 |

## 8. Image size

Runs at other sizes next to the 256 px run of the same model and attention (matched by model and attention tag).

| dataset | model | attention | px | mIoU | ms/img | peak GiB | train h |
|---|---|---|---|---|---|---|---|
| cub | segformer-b1 | cla | 256 -> 512 | 0.9105 -> 0.9285 | 9.3 -> 10.0 | 1.8 -> 3.5 | 0.23 -> 0.58 |
| cub | segformer-b1 | flick-conv3-r8 | 256 -> 512 | 0.9015 -> 0.9231 | 12.0 -> 12.1 | 4.7 -> 17.2 | 0.27 -> 0.73 |
| cub | segformer-b1 | flick-sector1 | 256 -> 512 | 0.9042 -> 0.9240 | 9.8 -> 10.6 | 1.9 -> 3.5 | 0.25 -> 0.68 |
| cub | segformer-b1 | flick-sector2 | 256 -> 512 | 0.8987 -> 0.9183 | 12.1 -> 12.1 | 1.9 -> 3.5 | 0.28 -> 0.72 |
| cub | segformer-b1 | flick-static3 | 256 -> 512 | 0.9056 -> 0.9237 | 6.1 -> 8.6 | 1.5 -> 2.9 | 0.18 -> 0.57 |
| cub | segformer-b1 | mha | 256 -> 512 | 0.9053 -> 0.9190 | 7.9 -> 8.1 | 1.6 -> 2.9 | 0.21 -> 0.52 |
| cub | segformer-b1 | mhla | 256 -> 512 | 0.9097 -> 0.9295 | 8.6 -> 9.2 | 1.8 -> 3.4 | 0.22 -> 0.55 |
| cub | unet | none | 256 -> 512 | 0.9259 -> 0.9043 | 3.9 -> 9.3 | 4.4 -> 12.1 | 0.35 -> 1.35 |
| cub | unet | rep-cla-lv3 | 256 -> 512 | 0.8841 -> 0.8685 | 12.8 -> 28.9 | 9.3 -> 21.8 | 0.66 -> 2.47 |
| cub | unet | rep-cla-lv5 | 256 -> 512 | 0.7809 -> 0.7493 | 26.6 -> 101.5 | 27.0 -> 14.5 | 1.79 -> 10.87 |
| cub | unet | rep-mha-lv3 | 256 -> 512 | 0.8889 -> 0.8742 | 10.5 -> 71.3 | 7.7 -> 18.5 | 0.67 -> 3.91 |
| pets | segformer-b1 | cla | 256 -> 512 | 0.9339 -> 0.9458 | 9.4 -> 9.7 | 1.8 -> 3.5 | 0.23 -> 0.57 |
| pets | segformer-b1 | flick-conv3-r8 | 256 -> 512 | 0.9235 -> 0.9406 | 11.9 -> 12.2 | 4.7 -> 17.2 | 0.26 -> 0.71 |
| pets | segformer-b1 | flick-sector1 | 256 -> 512 | 0.9235 -> 0.9358 | 9.8 -> 10.8 | 1.9 -> 3.5 | 0.25 -> 0.66 |
| pets | segformer-b1 | flick-sector2 | 256 -> 512 | 0.9216 -> 0.9359 | 12.0 -> 12.2 | 1.9 -> 3.5 | 0.27 -> 0.72 |
| pets | segformer-b1 | flick-static3 | 256 -> 512 | 0.9305 -> 0.9430 | 6.3 -> 8.8 | 1.5 -> 2.9 | 0.18 -> 0.56 |
| pets | segformer-b1 | mha | 256 -> 512 | 0.9343 -> 0.9373 | 8.0 -> 8.5 | 1.6 -> 2.9 | 0.21 -> 0.51 |
| pets | segformer-b1 | mhla | 256 -> 512 | 0.9380 -> 0.9474 | 8.8 -> 9.7 | 1.8 -> 3.4 | 0.22 -> 0.56 |
| pets | unet | none | 256 -> 512 | 0.9427 -> 0.9248 | 4.0 -> 9.2 | 4.4 -> 12.1 | 0.34 -> 1.32 |
| pets | unet | rep-cla-lv3 | 256 -> 512 | 0.9175 -> 0.8827 | 12.9 -> 28.9 | 9.3 -> 21.8 | 0.64 -> 2.42 |
| pets | unet | rep-cla-lv5 | 256 -> 512 | 0.8210 -> 0.7152 | 26.7 -> 101.5 | 27.0 -> 14.5 | 1.76 -> 10.69 |
| pets | unet | rep-mha-lv3 | 256 -> 512 | 0.9225 -> 0.9075 | 10.6 -> 71.3 | 7.7 -> 18.5 | 0.66 -> 3.83 |
| voc | segformer-b1 | cla | 256 -> 512 | 0.2487 -> 0.2697 | 9.7 -> 10.1 | 2.0 -> 3.8 | 0.12 -> 0.31 |
| voc | segformer-b1 | flick-conv3-r8 | 256 -> 512 | 0.2047 -> 0.2419 | 12.4 -> 12.4 | 4.7 -> 17.4 | 0.14 -> 0.37 |
| voc | segformer-b1 | flick-sector1 | 256 -> 512 | 0.1940 -> 0.2107 | 10.0 -> 11.0 | 2.0 -> 3.8 | 0.13 -> 0.35 |
| voc | segformer-b1 | flick-sector2 | 256 -> 512 | 0.1961 -> 0.2085 | 12.3 -> 12.5 | 2.0 -> 3.8 | 0.14 -> 0.38 |
| voc | segformer-b1 | flick-static3 | 256 -> 512 | 0.2589 -> 0.2767 | 6.2 -> 8.8 | 1.7 -> 3.2 | 0.09 -> 0.30 |
| voc | segformer-b1 | mha | 256 -> 512 | 0.2401 -> 0.2407 | 8.2 -> 8.5 | 1.7 -> 3.2 | 0.11 -> 0.28 |
| voc | segformer-b1 | mhla | 256 -> 512 | 0.2299 -> 0.2665 | 8.8 -> 9.8 | 2.0 -> 3.7 | 0.11 -> 0.29 |
| voc | unet | none | 256 -> 512 | 0.1554 -> 0.1136 | 4.1 -> 9.1 | 4.5 -> 12.1 | 0.18 -> 0.67 |
| voc | unet | rep-cla-lv3 | 256 -> 512 | 0.1775 -> 0.1291 | 13.0 -> 29.1 | 9.4 -> 21.9 | 0.33 -> 1.22 |
| voc | unet | rep-cla-lv5 | 256 -> 512 | 0.0927 -> 0.0878 | 26.9 -> 101.6 | 27.0 -> 14.6 | 0.88 -> 5.31 |
| voc | unet | rep-mha-lv3 | 256 -> 512 | 0.1543 -> 0.0881 | 10.6 -> 71.6 | 7.7 -> 18.6 | 0.34 -> 1.92 |

## 9. Pascal VOC per-class IoU (%)

| config | mIoU | background | aeroplane | bicycle | bird | boat | bottle | bus | car | cat | chair | cow | diningtable | dog | horse | motorbike | person | pottedplant | sheep | sofa | train | tvmonitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pspnet_rep_mha_s1 | **0.7609** | 94.2 | 88.3 | 58.1 | **89.1** | 78.0 | 76.3 | 91.0 | 81.8 | **89.7** | 33.9 | 84.3 | 59.9 | 83.1 | 79.7 | 80.4 | 83.0 | **60.9** | 80.7 | 47.9 | 85.0 | 72.7 |
| deeplabv3plus_cla | 0.7608 | 94.2 | 89.5 | **63.7** | 86.4 | 78.4 | **78.6** | 90.3 | 84.1 | 89.3 | 31.0 | 80.2 | 57.9 | **84.2** | 76.5 | 79.2 | 82.6 | 58.6 | 87.9 | 45.1 | 85.4 | 74.6 |
| deeplabv3plus | 0.7588 | 94.2 | 88.7 | 63.1 | 88.7 | 76.7 | 76.2 | 89.7 | 85.1 | 88.2 | 33.8 | 82.9 | 56.8 | 82.6 | 81.6 | 79.8 | 83.0 | 55.5 | 83.5 | 46.3 | 84.7 | 72.5 |
| deeplabv3plus_rep_cla | 0.7568 | 94.2 | **90.5** | 61.0 | 87.6 | 77.5 | 75.2 | 90.3 | 85.3 | 87.5 | 34.7 | 81.6 | 56.5 | 81.7 | 78.6 | **81.7** | 83.4 | 52.1 | 83.3 | 45.7 | 85.5 | 75.6 |
| deeplabv3plus_mha | 0.7565 | 94.2 | 88.4 | 62.9 | 86.7 | 77.4 | 78.5 | 90.5 | 85.1 | 87.5 | 30.4 | 79.9 | 56.4 | 80.1 | 77.7 | 78.1 | 82.4 | 57.2 | 87.6 | 46.3 | 86.4 | 74.9 |
| pspnet_rep_cla | 0.7556 | 94.0 | 88.9 | 58.6 | 88.3 | 75.2 | 76.7 | 91.3 | 83.9 | 86.5 | 32.7 | **85.6** | 58.9 | 80.9 | 80.3 | 81.0 | 82.3 | 53.2 | 83.5 | 45.8 | 85.6 | 73.0 |
| deeplabv3plus_rep_flick_linear | 0.7550 | 94.2 | 90.3 | 61.8 | 83.6 | 75.8 | 76.6 | 88.3 | 84.9 | 88.7 | 32.3 | 83.9 | 56.9 | 82.4 | 78.5 | 80.4 | 82.7 | 52.4 | **88.9** | 43.6 | 83.1 | **76.3** |
| pspnet_rep_flick_linear | 0.7528 | 94.0 | 88.6 | 57.6 | 86.5 | 72.8 | 77.4 | 90.8 | 83.3 | 87.3 | 32.6 | 85.5 | **60.0** | 79.7 | 80.6 | 79.6 | 82.0 | 53.2 | 83.1 | 46.0 | 85.1 | 75.3 |
| deeplabv3plus_rep_mha | 0.7526 | 94.2 | 88.3 | 62.3 | 88.6 | 76.1 | 73.0 | 91.0 | 81.6 | 88.7 | 34.2 | 79.7 | 55.2 | 82.0 | 77.7 | 80.0 | **83.6** | 56.0 | 80.5 | 48.0 | 86.1 | 73.7 |
| deeplabv3plus_rep_convnn | 0.7524 | **94.2** | 90.2 | 62.3 | 88.4 | 75.6 | 77.8 | 89.3 | 84.2 | 87.0 | **35.6** | 81.9 | 56.0 | 80.9 | 76.3 | 80.6 | 82.8 | 54.2 | 83.5 | 43.0 | 84.3 | 71.8 |
| pspnet_rep_flick_linear_s1 | 0.7522 | 94.0 | 88.3 | 57.6 | 87.2 | 77.1 | 76.5 | 91.3 | 83.7 | 87.7 | 32.8 | 80.6 | 59.2 | 82.2 | 75.1 | 81.4 | 82.1 | 54.0 | 81.9 | 49.0 | 84.6 | 73.3 |
| pspnet_rep_mha | 0.7511 | 94.1 | 89.8 | 57.1 | 88.1 | 76.8 | 77.5 | 89.7 | 85.5 | 88.8 | 31.9 | 77.6 | 56.6 | 82.6 | 74.5 | 80.2 | 83.1 | 55.8 | 80.7 | 45.9 | **87.0** | 74.0 |
| pspnet_mha | 0.7500 | 94.0 | 88.5 | 59.0 | 87.4 | 74.2 | 77.7 | 86.5 | 85.0 | 88.1 | 33.5 | 81.5 | 56.3 | 82.2 | 79.2 | 79.6 | 82.7 | 55.8 | 84.8 | 42.5 | 82.3 | 74.1 |
| pspnet_cla | 0.7497 | 93.9 | 87.0 | 58.7 | 88.4 | 73.0 | 76.5 | 88.7 | 84.4 | 86.9 | 31.1 | 82.3 | 56.7 | 81.3 | 80.7 | 79.8 | 81.8 | 56.2 | 85.0 | 42.5 | 83.6 | 75.8 |
| pspnet_rep_cla_s2 | 0.7495 | 93.9 | 87.0 | 57.4 | 86.6 | 76.1 | 76.7 | 90.1 | 83.3 | 87.7 | 32.0 | 83.3 | 54.6 | 83.1 | 78.7 | 81.1 | 82.2 | 53.9 | 81.4 | **51.1** | 83.0 | 70.8 |
| pspnet_rep_cla_s1 | 0.7483 | 94.1 | 88.1 | 58.5 | 87.6 | 75.3 | 74.7 | 88.8 | 84.0 | 88.0 | 33.7 | 82.1 | 58.1 | 82.8 | 77.8 | 81.5 | 82.4 | 55.0 | 77.7 | 48.6 | 80.9 | 72.0 |
| pspnet_s1 | 0.7479 | 94.0 | 87.5 | 58.5 | 86.5 | 76.4 | 68.9 | 89.1 | 82.7 | 87.9 | 28.0 | 82.2 | 57.9 | 83.3 | **82.0** | 81.3 | 81.8 | 56.8 | 81.9 | 44.9 | 84.0 | 74.8 |
| pspnet_rep_flick_linear_s2 | 0.7479 | 93.7 | 87.7 | 57.4 | 86.2 | 76.7 | 75.4 | 91.5 | 82.9 | 86.3 | 31.0 | 84.2 | 55.1 | 80.1 | 78.5 | 80.5 | 81.8 | 55.2 | 81.5 | 47.5 | 84.5 | 72.9 |
| deeplabv3plus_rep_flick_conv3 | 0.7477 | 94.1 | 90.3 | 60.8 | 85.5 | 75.8 | 76.7 | 90.2 | 84.7 | 87.3 | 32.2 | 81.6 | 56.1 | 82.0 | 76.3 | 79.9 | 82.4 | 51.4 | 81.5 | 39.5 | 86.1 | 75.7 |
| pspnet_rep_mha_s2 | 0.7469 | 93.9 | 87.1 | 55.1 | 83.8 | 73.3 | 74.8 | 89.7 | 83.3 | 88.3 | 32.9 | 83.2 | 57.2 | 82.2 | 78.7 | 78.4 | 83.1 | 59.1 | 82.0 | 50.2 | 79.7 | 72.7 |
| pspnet_s2 | 0.7468 | 93.9 | 85.7 | 58.0 | 87.4 | 77.3 | 70.8 | 90.3 | 83.1 | 87.0 | 32.4 | 77.3 | 58.1 | 82.6 | 77.1 | 79.4 | 82.3 | 59.3 | 80.7 | 45.5 | 84.5 | 75.5 |
| pspnet_rep_flick_conv3_s1 | 0.7461 | 93.8 | 88.0 | 57.7 | 87.7 | 75.9 | 76.1 | 90.8 | 82.9 | 85.1 | 32.7 | 82.0 | 56.6 | 80.1 | 75.5 | 80.7 | 82.0 | 53.8 | 84.1 | 44.4 | 83.7 | 73.2 |
| deeplabv3plus_rep_flick_regional2 | 0.7459 | 94.1 | 89.2 | 60.6 | 84.5 | 72.1 | 73.0 | 89.0 | **85.6** | 87.4 | 33.0 | 80.6 | 57.9 | 80.5 | 75.3 | 80.5 | 82.9 | 55.5 | 86.3 | 42.9 | 82.3 | 73.1 |
| pspnet_rep_flick_conv3 | 0.7453 | 94.0 | 88.2 | 57.4 | 85.8 | 73.5 | 76.2 | 90.5 | 84.0 | 87.6 | 29.8 | 81.5 | 58.0 | 79.7 | 78.8 | 78.5 | 82.1 | 54.4 | 81.4 | 43.7 | 84.4 | 75.7 |
| pspnet_rep_flick_regional2_s2 | 0.7447 | 93.8 | 85.6 | 58.3 | 85.4 | 75.4 | 72.2 | **91.8** | 83.1 | 87.9 | 31.2 | 81.8 | 59.5 | 82.2 | 78.7 | 80.6 | 81.8 | 53.8 | 80.6 | 41.7 | 84.8 | 73.5 |
| pspnet_rep_flick_conv3_s2 | 0.7420 | 93.7 | 86.5 | 57.7 | 85.4 | **78.9** | 74.4 | 90.2 | 83.2 | 83.9 | 31.7 | 84.0 | 53.4 | 78.1 | 80.2 | 80.0 | 81.7 | 54.0 | 80.6 | 43.6 | 83.8 | 73.1 |
| pspnet_rep_flick_regional2_s1 | 0.7400 | 93.8 | 86.3 | 55.9 | 86.9 | 74.4 | 71.3 | 90.3 | 82.3 | 86.7 | 30.0 | 80.5 | 58.7 | 80.2 | 77.6 | 80.1 | 82.3 | 54.0 | 82.8 | 43.5 | 82.5 | 73.9 |
| pspnet | 0.7346 | 93.8 | 86.9 | 57.3 | 87.2 | 73.5 | 72.8 | 89.7 | 84.5 | 86.6 | 29.5 | 77.1 | 53.4 | 79.6 | 76.3 | 78.5 | 82.4 | 54.1 | 79.0 | 39.6 | 85.0 | 76.0 |
| pspnet_rep_flick_regional2 | 0.7333 | 93.8 | 86.8 | 56.0 | 83.2 | 71.3 | 74.9 | 88.1 | 83.5 | 86.3 | 30.8 | 78.7 | 57.3 | 77.1 | 76.4 | 79.4 | 82.1 | 52.5 | 83.1 | 42.5 | 83.3 | 73.0 |
| deeplabv3plus_rep_flick_static3 | 0.7315 | 93.7 | 86.3 | 61.3 | 82.5 | 70.8 | 73.4 | 88.4 | 82.9 | 86.6 | 31.0 | 81.6 | 55.4 | 81.1 | 77.7 | 76.9 | 81.9 | 46.0 | 80.1 | 39.8 | 83.4 | 75.2 |
| pspnet_rep_flick_static3 | 0.7072 | 93.2 | 85.7 | 53.4 | 81.4 | 68.0 | 68.9 | 88.9 | 81.4 | 83.0 | 28.5 | 78.5 | 53.1 | 76.9 | 72.4 | 72.8 | 80.8 | 48.8 | 78.9 | 42.5 | 79.5 | 68.4 |
| pspnet_rep_flick_static3_s1 | 0.7066 | 93.2 | 84.9 | 52.8 | 81.2 | 69.3 | 68.3 | 90.0 | 80.4 | 84.3 | 29.1 | 78.7 | 52.6 | 79.6 | 73.9 | 73.0 | 81.2 | 44.7 | 78.1 | 39.1 | 79.5 | 69.9 |
| fcn8s | 0.7042 | 93.0 | 83.7 | 58.2 | 83.1 | 68.4 | 72.3 | 85.2 | 82.5 | 84.4 | 26.8 | 73.3 | 52.5 | 76.8 | 70.9 | 75.0 | 80.4 | 44.1 | 78.4 | 41.0 | 80.5 | 68.1 |
| pspnet_rep_flick_static3_s2 | 0.7008 | 93.1 | 83.9 | 53.7 | 79.4 | 68.1 | 67.8 | 85.3 | 80.2 | 82.9 | 29.9 | 76.0 | 51.1 | 76.3 | 71.0 | 76.0 | 80.7 | 48.4 | 75.7 | 41.7 | 82.0 | 68.4 |
| deeplabv3plus_rep_none | 0.6924 | 93.2 | 86.3 | 57.8 | 80.7 | 69.8 | 68.3 | 81.0 | 79.2 | 82.0 | 27.0 | 73.0 | 49.4 | 75.5 | 70.6 | 71.7 | 81.7 | 47.6 | 74.6 | 39.6 | 76.4 | 68.6 |
| pspnet_rep_none | 0.6763 | 92.8 | 84.3 | 52.0 | 79.2 | 67.2 | 68.3 | 82.5 | 79.5 | 80.8 | 26.8 | 70.0 | 44.6 | 73.4 | 67.1 | 69.5 | 80.7 | 44.7 | 72.5 | 40.5 | 76.6 | 66.9 |
| segnet | 0.6279 | 92.4 | 81.2 | 50.6 | 73.3 | 60.0 | 56.8 | 77.7 | 73.8 | 78.4 | 20.7 | 61.8 | 46.3 | 71.1 | 57.2 | 70.5 | 78.4 | 38.9 | 61.3 | 35.7 | 69.6 | 63.0 |
| segformer_b2_flick_static3_s2 | 0.2871 | 83.3 | 40.4 | 15.2 | 17.8 | 20.4 | 6.1 | 53.7 | 38.4 | 31.7 | 6.5 | 21.9 | 23.6 | 23.4 | 20.0 | 32.6 | 50.2 | 9.7 | 21.2 | 11.7 | 43.2 | 31.8 |
| segformer_b1_flick_static3_512 | 0.2767 | 83.4 | 43.9 | 13.6 | 21.6 | 22.1 | 10.0 | 48.3 | 41.0 | 29.6 | 6.2 | 21.9 | 14.6 | 22.5 | 18.3 | 31.4 | 48.0 | 10.7 | 27.1 | 12.3 | 40.0 | 14.5 |
| segformer_b1_cla_512 | 0.2697 | 82.6 | 46.7 | 17.2 | 25.0 | 19.3 | 10.2 | 44.0 | 31.6 | 27.1 | 4.3 | 19.3 | 17.2 | 21.0 | 19.3 | 29.9 | 46.1 | 7.4 | 30.9 | 11.8 | 38.2 | 17.2 |
| segformer_b2_flick_static3_s1 | 0.2690 | 82.6 | 38.8 | 13.2 | 18.5 | 19.0 | 6.3 | 48.2 | 36.3 | 28.8 | 6.0 | 19.4 | 18.1 | 24.3 | 17.2 | 28.0 | 46.5 | 8.4 | 27.1 | 11.8 | 38.2 | 27.8 |
| segformer_b2_cla_s2 | 0.2675 | 82.3 | 40.4 | 14.2 | 16.1 | 22.5 | 8.2 | 44.6 | 36.8 | 28.4 | 7.5 | 15.9 | 24.5 | 18.5 | 16.3 | 28.4 | 44.4 | 12.0 | 22.2 | 9.2 | 36.5 | 32.9 |
| segformer_b1_mhla_512 | 0.2665 | 82.4 | 42.3 | 19.9 | 22.4 | 22.3 | 13.8 | 44.5 | 30.6 | 27.1 | 6.0 | 20.6 | 16.4 | 16.7 | 19.2 | 30.7 | 44.7 | 9.8 | 21.7 | 10.8 | 39.4 | 18.3 |
| segformer_b2_flick_static3 | 0.2634 | 82.8 | 35.2 | 9.9 | 18.8 | 18.0 | 8.0 | 47.3 | 38.9 | 27.8 | 5.3 | 17.6 | 18.9 | 20.1 | 20.5 | 31.4 | 48.4 | 8.7 | 25.6 | 13.0 | 35.1 | 21.8 |
| segformer_b2_cla | 0.2590 | 82.1 | 40.0 | 15.7 | 18.9 | 19.4 | 8.1 | 40.6 | 36.4 | 27.2 | 6.3 | 16.5 | 22.1 | 18.8 | 17.7 | 28.2 | 44.0 | 6.1 | 22.5 | 11.1 | 37.7 | 24.6 |
| segformer_b1_flick_static3 | 0.2589 | 82.3 | 36.5 | 9.2 | 17.9 | 20.5 | 10.5 | 45.7 | 38.6 | 26.0 | 4.4 | 19.4 | 19.6 | 19.9 | 20.0 | 28.4 | 46.9 | 7.4 | 26.1 | 6.2 | 35.6 | 22.5 |
| segformer_b1_cla_loc3 | 0.2586 | 81.9 | 38.4 | 15.3 | 17.1 | 20.8 | 10.5 | 38.4 | 36.6 | 26.3 | 6.0 | 17.9 | 20.9 | 16.6 | 24.6 | 31.9 | 44.3 | 7.1 | 25.8 | 7.2 | 31.6 | 23.8 |
| segformer_b2_mha_s2 | 0.2556 | 81.6 | 39.8 | 11.4 | 16.5 | 23.3 | 9.4 | 41.9 | 33.2 | 26.0 | 4.2 | 18.0 | 21.5 | 19.0 | 18.4 | 32.4 | 43.0 | 5.4 | 22.4 | 7.0 | 36.0 | 26.4 |
| segformer_b2_cla_s1 | 0.2555 | 81.7 | 40.7 | 13.7 | 19.0 | 22.8 | 7.8 | 38.2 | 36.0 | 23.1 | 3.2 | 17.8 | 20.4 | 14.9 | 17.9 | 29.1 | 43.7 | 12.7 | 26.5 | 7.5 | 36.2 | 23.4 |
| segformer_b2_mhla | 0.2545 | 82.1 | 39.6 | 16.3 | 19.0 | 19.7 | 5.2 | 39.8 | 36.6 | 25.7 | 5.5 | 18.9 | 16.2 | 18.0 | 19.3 | 27.7 | 45.1 | 7.5 | 19.5 | 8.0 | 37.8 | 26.9 |
| segformer_b1_cla_blk2_loc3 | 0.2529 | 82.0 | 38.2 | 14.3 | 19.5 | 21.7 | 5.6 | 38.0 | 34.8 | 25.8 | 5.0 | 20.8 | 19.1 | 16.5 | 20.2 | 28.7 | 44.0 | 4.8 | 25.1 | 7.6 | 33.4 | 26.1 |
| segformer_b2_mha_s1 | 0.2499 | 81.7 | 38.1 | 10.1 | 15.3 | 18.3 | 9.6 | 34.6 | 39.7 | 27.1 | 4.1 | 15.5 | 23.8 | 17.8 | 15.7 | 29.8 | 42.8 | 10.0 | 19.1 | 8.9 | 34.5 | 28.3 |
| segformer_b1_cla | 0.2487 | 81.5 | 37.9 | 11.7 | 16.7 | 16.8 | 7.4 | 41.5 | 35.5 | 24.7 | 5.0 | 17.3 | 20.1 | 17.3 | 18.7 | 24.7 | 42.6 | 9.9 | 24.4 | 10.4 | 35.0 | 23.3 |
| segformer_b1_cla_softmax | 0.2468 | 81.6 | 37.3 | 11.1 | 19.5 | 18.8 | 5.6 | 40.2 | 36.5 | 23.8 | 3.7 | 18.8 | 17.9 | 12.2 | 21.9 | 30.6 | 43.0 | 7.6 | 19.0 | 13.6 | 33.2 | 22.5 |
| segformer_b2_mha | 0.2436 | 81.4 | 36.2 | 13.1 | 18.9 | 17.1 | 9.6 | 41.6 | 36.8 | 24.2 | 4.0 | 14.4 | 14.8 | 12.9 | 18.7 | 29.1 | 42.1 | 7.8 | 20.9 | 8.4 | 34.9 | 24.4 |
| segformer_b1_flick_conv3_512 | 0.2419 | 81.2 | 43.2 | 11.7 | 19.0 | 17.2 | 9.6 | 40.7 | 29.4 | 24.8 | 4.5 | 19.7 | 11.3 | 18.0 | 17.8 | 27.5 | 42.2 | 5.3 | 28.1 | 8.1 | 33.1 | 15.6 |
| segformer_b1_cla_relu | 0.2414 | 81.2 | 40.9 | 11.8 | 16.2 | 17.1 | 10.4 | 35.0 | 30.2 | 26.3 | 4.3 | 20.1 | 17.3 | 17.7 | 20.0 | 28.6 | 42.0 | 6.1 | 19.5 | 8.9 | 30.9 | 22.6 |
| segformer_b1_mha_512 | 0.2407 | 81.2 | 37.6 | 12.3 | 21.1 | 21.9 | 11.0 | 40.0 | 26.4 | 25.5 | 1.5 | 20.7 | 15.4 | 18.6 | 18.1 | 27.9 | 42.0 | 4.7 | 26.8 | 8.0 | 33.6 | 11.3 |
| segformer_b1_cla_convbackend | 0.2403 | 81.5 | 39.8 | 10.9 | 15.7 | 15.4 | 11.6 | 38.5 | 33.3 | 26.3 | 3.2 | 16.8 | 18.6 | 12.4 | 18.0 | 28.3 | 44.0 | 6.6 | 18.4 | 9.8 | 32.5 | 23.0 |
| segformer_b1_mha | 0.2401 | 81.2 | 39.5 | 11.5 | 15.8 | 19.4 | 7.2 | 39.0 | 38.7 | 24.2 | 3.1 | 14.0 | 18.8 | 19.9 | 17.3 | 27.9 | 41.7 | 4.3 | 20.7 | 7.5 | 35.2 | 17.4 |
| segformer_b1_cla_blk2 | 0.2338 | 81.3 | 36.5 | 12.8 | 14.9 | 17.0 | 8.9 | 35.1 | 32.2 | 24.7 | 3.9 | 13.5 | 18.0 | 12.8 | 19.6 | 27.7 | 42.6 | 6.2 | 18.9 | 9.6 | 32.0 | 22.9 |
| segformer_b1_cla_blk4 | 0.2306 | 81.1 | 36.5 | 11.6 | 15.4 | 15.4 | 5.3 | 35.5 | 32.3 | 23.9 | 3.6 | 15.4 | 19.5 | 12.6 | 20.9 | 25.4 | 40.4 | 5.9 | 19.2 | 7.8 | 33.7 | 22.8 |
| segformer_b1_cla_kv2 | 0.2300 | 80.7 | 35.8 | 12.1 | 13.1 | 19.1 | 9.8 | 34.2 | 29.2 | 27.5 | 4.1 | 20.1 | 13.6 | 14.9 | 15.8 | 26.4 | 40.1 | 6.3 | 19.3 | 8.2 | 32.6 | 20.2 |
| segformer_b1_mhla | 0.2299 | 80.9 | 38.7 | 12.4 | 15.7 | 18.1 | 8.1 | 35.2 | 31.6 | 23.9 | 4.5 | 13.6 | 15.2 | 12.6 | 18.2 | 23.5 | 42.5 | 6.4 | 17.6 | 8.0 | 36.1 | 19.9 |
| segformer_b1_cla_focused | 0.2296 | 81.0 | 39.4 | 6.7 | 15.4 | 18.8 | 6.7 | 36.0 | 33.9 | 25.4 | 4.8 | 14.3 | 14.7 | 15.2 | 19.2 | 27.9 | 40.7 | 9.1 | 16.2 | 5.8 | 31.3 | 19.6 |
| segformer_b2_flick_regional2 | 0.2294 | 80.6 | 32.7 | 8.8 | 15.0 | 19.7 | 10.3 | 37.0 | 28.7 | 22.1 | 4.2 | 24.0 | 16.9 | 15.0 | 16.3 | 26.2 | 42.2 | 3.9 | 20.0 | 7.0 | 30.2 | 21.1 |
| segformer_b2_flick_linear_s1 | 0.2274 | 81.2 | 36.9 | 9.5 | 15.0 | 16.5 | 6.9 | 37.5 | 28.0 | 23.6 | 4.9 | 15.3 | 14.6 | 17.5 | 15.7 | 22.2 | 40.4 | 4.8 | 28.3 | 7.9 | 31.0 | 19.8 |
| segformer_b0_mhla | 0.2202 | 80.5 | 36.8 | 4.2 | 12.8 | 16.1 | 4.8 | 39.3 | 28.9 | 23.6 | 2.5 | 15.3 | 12.8 | 16.1 | 17.2 | 27.3 | 40.2 | 3.8 | 21.3 | 5.4 | 32.4 | 21.3 |
| segformer_b2_flick_regional2_s1 | 0.2163 | 80.7 | 35.0 | 10.0 | 14.0 | 18.2 | 7.4 | 33.5 | 22.6 | 23.5 | 3.5 | 16.8 | 15.3 | 16.2 | 13.7 | 22.4 | 39.4 | 7.7 | 22.1 | 6.0 | 29.3 | 17.0 |
| segformer_b0_cla | 0.2150 | 80.2 | 29.7 | 5.1 | 14.4 | 16.5 | 8.6 | 34.7 | 29.1 | 19.4 | 3.3 | 15.5 | 16.2 | 15.6 | 17.4 | 24.4 | 39.6 | 4.2 | 20.4 | 5.9 | 31.3 | 19.8 |
| segformer_b2_flick_linear | 0.2144 | 80.6 | 33.3 | 7.0 | 12.5 | 17.6 | 8.9 | 33.7 | 28.2 | 20.6 | 3.7 | 16.2 | 13.7 | 16.2 | 16.6 | 23.4 | 40.8 | 7.7 | 20.3 | 4.0 | 29.6 | 15.6 |
| segformer_b2_flick_conv3_s1 | 0.2130 | 80.4 | 30.7 | 6.6 | 11.1 | 18.7 | 8.8 | 35.2 | 23.6 | 21.8 | 4.0 | 23.3 | 15.2 | 14.1 | 14.2 | 19.6 | 41.6 | 8.3 | 23.3 | 4.4 | 27.9 | 14.5 |
| segformer_b0_mha | 0.2117 | 80.1 | 34.2 | 5.1 | 12.1 | 16.6 | 6.0 | 36.6 | 31.8 | 23.7 | 1.7 | 11.5 | 14.2 | 13.8 | 15.5 | 25.4 | 37.7 | 5.2 | 17.0 | 4.8 | 27.2 | 24.3 |
| segformer_b1_flick_linear_512 | 0.2107 | 80.5 | 34.8 | 10.3 | 16.7 | 16.7 | 4.5 | 32.4 | 23.6 | 20.7 | 4.6 | 15.5 | 13.3 | 17.0 | 13.8 | 23.4 | 38.2 | 10.4 | 21.9 | 4.7 | 26.2 | 13.3 |
| segformer_b2_flick_linear_s2 | 0.2106 | 79.6 | 31.9 | 11.1 | 12.2 | 18.9 | 6.7 | 34.5 | 25.3 | 19.3 | 4.3 | 20.4 | 11.7 | 13.6 | 17.4 | 24.2 | 40.4 | 3.6 | 19.3 | 9.1 | 27.8 | 11.1 |
| segformer_b0_convnn | 0.2102 | 79.5 | 33.0 | 6.7 | 13.4 | 16.4 | 3.2 | 37.7 | 28.5 | 23.1 | 1.5 | 12.5 | 17.9 | 16.3 | 11.3 | 25.3 | 38.9 | 3.3 | 22.0 | 4.5 | 31.8 | 14.8 |
| segformer_b2_flick_conv3 | 0.2098 | 80.1 | 28.6 | 5.9 | 12.3 | 16.8 | 5.2 | 32.2 | 29.9 | 22.7 | 4.4 | 15.9 | 16.7 | 19.4 | 15.3 | 19.7 | 40.4 | 6.7 | 21.8 | 3.9 | 27.7 | 14.9 |
| segformer_b1_flick_regional2_512 | 0.2085 | 80.7 | 38.3 | 9.6 | 16.3 | 20.2 | 8.1 | 36.5 | 23.3 | 20.4 | 1.8 | 11.9 | 13.7 | 11.3 | 13.9 | 22.7 | 36.7 | 2.0 | 21.4 | 4.0 | 30.2 | 14.6 |
| segformer_b1_flick_conv3 | 0.2047 | 80.0 | 32.9 | 8.1 | 10.9 | 20.1 | 5.0 | 33.1 | 24.8 | 20.1 | 2.5 | 15.1 | 15.6 | 16.5 | 16.2 | 22.6 | 38.0 | 3.8 | 18.8 | 5.3 | 25.4 | 15.2 |
| segformer_b0_kvt | 0.2036 | 79.7 | 29.0 | 4.9 | 12.5 | 15.9 | 3.7 | 33.0 | 31.0 | 22.9 | 2.8 | 8.0 | 11.5 | 12.7 | 17.5 | 26.4 | 37.8 | 3.2 | 21.2 | 4.5 | 29.6 | 19.9 |
| segformer_b2_flick_conv3_s2 | 0.2011 | 79.8 | 25.8 | 6.7 | 13.5 | 15.6 | 8.3 | 35.3 | 23.1 | 20.0 | 2.7 | 21.0 | 12.3 | 12.9 | 16.8 | 18.8 | 36.8 | 5.5 | 22.0 | 5.1 | 24.4 | 16.0 |
| unet_mhla_lv3 | 0.1966 | 83.2 | 34.6 | 0.0 | 5.7 | 4.1 | 2.4 | 42.7 | 38.0 | 35.0 | 0.1 | 8.5 | 4.5 | 14.1 | 16.9 | 24.6 | 42.7 | 0.7 | 19.4 | 4.2 | 27.8 | 3.5 |
| segformer_b1_flick_regional2 | 0.1961 | 79.5 | 28.1 | 4.8 | 11.2 | 18.6 | 7.2 | 34.1 | 24.8 | 20.5 | 2.0 | 14.4 | 12.4 | 13.8 | 14.6 | 22.1 | 35.0 | 6.4 | 17.8 | 5.9 | 24.4 | 14.3 |
| unet_cla_lv3 | 0.1944 | 82.8 | 31.5 | 0.0 | 6.7 | 2.9 | 1.5 | 40.0 | 34.3 | 33.6 | 0.3 | 8.4 | 2.4 | 19.6 | 17.7 | 28.9 | 42.8 | 0.5 | 19.7 | 4.1 | 27.5 | 3.1 |
| segformer_b1_flick_linear | 0.1940 | 79.7 | 31.1 | 5.7 | 15.7 | 17.7 | 6.6 | 29.4 | 21.4 | 20.0 | 3.2 | 13.6 | 14.9 | 12.3 | 13.1 | 20.9 | 36.6 | 4.2 | 17.0 | 3.8 | 25.0 | 15.2 |
| unet_mhla | 0.1934 | 82.6 | 31.8 | 0.0 | 0.0 | 3.9 | 0.0 | 39.3 | 38.7 | 31.8 | 0.3 | 14.1 | 3.0 | 12.8 | 17.7 | 26.9 | 42.8 | 2.4 | 26.2 | 0.3 | 28.8 | 2.4 |
| unet_rep_lv2_flick_conv3 | 0.1877 | 81.7 | 33.8 | 0.0 | 5.5 | 8.5 | 0.6 | 31.6 | 31.9 | 34.6 | 0.2 | 21.4 | 0.9 | 16.4 | 12.2 | 22.6 | 37.9 | 1.6 | 24.2 | 0.0 | 23.8 | 4.6 |
| segformer_b2_flick_regional2_s2 | 0.1815 | 79.2 | 26.8 | 3.7 | 10.9 | 14.4 | 2.9 | 33.9 | 20.3 | 19.5 | 2.0 | 12.0 | 9.2 | 13.9 | 13.4 | 19.6 | 34.6 | 2.2 | 19.1 | 4.6 | 26.8 | 12.1 |
| unet_rep_cla_lv3 | 0.1775 | 79.6 | 32.8 | 0.0 | 14.9 | 6.0 | 0.0 | 26.5 | 23.8 | 31.8 | 0.0 | 14.1 | 1.9 | 11.8 | 14.2 | 23.7 | 36.0 | 1.7 | 25.8 | 0.0 | 23.7 | 4.6 |
| unet_mha_lv3 | 0.1764 | 82.0 | 30.4 | 0.0 | 0.9 | 4.3 | 0.2 | 36.4 | 29.9 | 32.9 | 0.1 | 9.2 | 0.9 | 15.3 | 13.6 | 25.7 | 40.9 | 1.0 | 18.4 | 4.2 | 18.8 | 5.4 |
| unet_rep_cla_lv1 | 0.1746 | 82.2 | 24.2 | 0.0 | 0.7 | 3.8 | 0.0 | 38.0 | 26.6 | 35.9 | 0.0 | 1.5 | 1.3 | 15.3 | 16.0 | 27.2 | 39.6 | 0.9 | 22.1 | 3.4 | 27.5 | 0.5 |
| unet_rep_mhla_lv3 | 0.1735 | 79.5 | 29.9 | 0.0 | 16.0 | 4.2 | 0.0 | 29.8 | 26.9 | 28.7 | 0.0 | 5.6 | 2.0 | 16.4 | 13.9 | 23.1 | 36.7 | 0.7 | 22.7 | 0.8 | 20.0 | 7.6 |
| unet_rep_cla_lv2 | 0.1701 | 80.7 | 36.7 | 0.0 | 1.0 | 6.2 | 0.0 | 31.7 | 30.0 | 34.5 | 0.0 | 7.3 | 1.2 | 16.4 | 14.6 | 22.6 | 34.8 | 2.7 | 21.2 | 0.2 | 14.6 | 0.6 |
| unet_rep_cla_lv2_loc3 | 0.1663 | 81.2 | 31.7 | 0.0 | 1.8 | 4.4 | 0.0 | 28.1 | 27.5 | 32.4 | 0.0 | 8.3 | 0.3 | 19.4 | 13.7 | 18.7 | 38.2 | 1.2 | 16.9 | 0.1 | 22.4 | 3.0 |
| unet_rep_cla_lv2_d1 | 0.1652 | 80.5 | 33.3 | 0.0 | 0.1 | 3.4 | 0.1 | 34.4 | 31.2 | 30.2 | 0.0 | 2.5 | 0.3 | 15.3 | 14.8 | 20.9 | 35.8 | 2.5 | 18.7 | 0.0 | 21.5 | 1.3 |
| unet_flick_linear | 0.1624 | 83.4 | 19.8 | 0.0 | 0.7 | 0.8 | 0.1 | 28.8 | 38.4 | 33.3 | 0.3 | 3.3 | 0.8 | 9.7 | 16.3 | 19.2 | 44.1 | 1.5 | 14.8 | 0.9 | 24.4 | 0.6 |
| unet_rep_none_lv1 | 0.1612 | 83.3 | 20.6 | 0.0 | 1.2 | 4.6 | 0.0 | 35.2 | 31.8 | 27.8 | 0.3 | 2.2 | 1.2 | 10.4 | 9.4 | 26.2 | 43.4 | 1.7 | 24.6 | 0.6 | 13.9 | 0.0 |
| unet_flick_static3 | 0.1586 | 83.6 | 10.8 | 0.0 | 1.0 | 0.8 | 0.0 | 44.1 | 40.5 | 31.3 | 0.0 | 0.2 | 1.2 | 10.6 | 10.4 | 21.1 | 45.3 | 0.0 | 16.8 | 0.0 | 15.2 | 0.0 |
| unet_flick_regional2 | 0.1568 | 83.3 | 20.4 | 0.0 | 1.9 | 1.0 | 0.1 | 32.4 | 39.2 | 30.1 | 0.0 | 0.9 | 0.7 | 10.0 | 13.8 | 21.4 | 43.6 | 1.5 | 11.9 | 0.6 | 16.3 | 0.1 |
| unet | 0.1554 | 83.5 | 11.1 | 0.0 | 1.1 | 0.9 | 0.0 | 36.6 | 34.1 | 29.1 | 0.0 | 1.3 | 1.4 | 11.9 | 11.5 | 23.9 | 47.0 | 1.9 | 11.7 | 0.4 | 18.8 | 0.0 |
| unet_rep_mha_lv3 | 0.1543 | 79.2 | 30.2 | 0.0 | 7.4 | 4.2 | 0.0 | 32.1 | 20.1 | 28.0 | 0.0 | 2.1 | 0.5 | 12.0 | 11.6 | 19.0 | 33.7 | 0.5 | 24.0 | 0.0 | 16.1 | 3.0 |
| unet_rep_cla_lv2_hd32 | 0.1536 | 80.9 | 25.4 | 0.0 | 1.2 | 3.7 | 0.0 | 30.2 | 26.3 | 29.3 | 0.0 | 3.9 | 0.0 | 15.8 | 10.5 | 20.8 | 38.7 | 1.4 | 15.7 | 0.0 | 18.6 | 0.3 |
| unet_flick_conv3 | 0.1528 | 83.4 | 12.1 | 0.0 | 0.8 | 0.8 | 0.0 | 33.7 | 34.4 | 29.0 | 0.0 | 0.2 | 0.2 | 10.4 | 14.2 | 20.7 | 45.7 | 1.2 | 8.9 | 0.0 | 25.2 | 0.0 |
| unet_cla | 0.1487 | 82.7 | 3.2 | 0.0 | 0.0 | 0.0 | 0.0 | 25.5 | 27.7 | 31.7 | 0.1 | 2.3 | 1.4 | 13.4 | 17.3 | 20.4 | 43.8 | 1.9 | 14.8 | 0.0 | 24.4 | 1.7 |
| unet_rep_mhla_lv1 | 0.1459 | 82.2 | 4.9 | 0.0 | 1.1 | 0.0 | 0.0 | 33.3 | 30.8 | 29.7 | 0.0 | 0.2 | 0.3 | 18.8 | 3.1 | 25.3 | 42.0 | 1.0 | 10.6 | 0.0 | 23.1 | 0.0 |
| unet_rep_cla_lv2_relu | 0.1428 | 80.9 | 22.6 | 0.0 | 1.0 | 0.1 | 0.0 | 22.0 | 19.0 | 30.3 | 0.0 | 4.5 | 0.0 | 12.2 | 13.7 | 21.1 | 35.0 | 0.8 | 18.9 | 0.0 | 17.4 | 0.6 |
| unet_rep_cla_lv2_softmax | 0.1420 | 81.0 | 2.8 | 0.0 | 0.2 | 0.8 | 0.0 | 32.8 | 24.6 | 29.9 | 0.8 | 12.1 | 0.1 | 13.2 | 8.9 | 19.9 | 35.0 | 1.1 | 19.9 | 0.1 | 14.8 | 0.1 |
| unet_rep_lv2_flick_regional2 | 0.1370 | 80.6 | 4.7 | 0.0 | 0.2 | 0.3 | 0.0 | 28.3 | 30.2 | 26.8 | 0.0 | 1.8 | 0.4 | 8.1 | 4.3 | 23.1 | 39.4 | 1.2 | 16.5 | 0.0 | 21.8 | 0.0 |
| unet_rep_lv2_flick_linear | 0.1338 | 80.8 | 6.1 | 0.0 | 0.1 | 2.5 | 0.0 | 31.4 | 27.8 | 29.3 | 0.0 | 0.8 | 0.4 | 10.0 | 6.0 | 20.6 | 35.4 | 0.7 | 10.4 | 0.0 | 17.1 | 1.6 |
| unet_rep_none_lv2 | 0.1336 | 81.5 | 11.2 | 0.0 | 0.9 | 0.2 | 0.0 | 22.7 | 19.6 | 26.4 | 1.5 | 4.8 | 0.6 | 6.9 | 8.8 | 22.3 | 37.2 | 1.4 | 18.9 | 1.5 | 13.0 | 1.2 |
| unet_rep_lv2_flick_static3 | 0.1325 | 81.8 | 12.7 | 0.0 | 0.1 | 0.0 | 0.0 | 20.2 | 31.7 | 27.8 | 0.0 | 0.3 | 0.1 | 14.0 | 11.6 | 19.6 | 39.7 | 0.1 | 0.9 | 0.5 | 17.2 | 0.0 |
| unet_rep_cla_lv2_blk2_loc3 | 0.1295 | 82.0 | 4.0 | 0.0 | 0.3 | 0.0 | 0.0 | 26.7 | 27.0 | 29.6 | 0.0 | 3.2 | 0.0 | 13.4 | 10.7 | 17.9 | 37.6 | 0.8 | 2.8 | 0.0 | 15.9 | 0.0 |
| unet_rep_cla_lv3_512 | 0.1291 | 76.6 | 21.5 | 0.0 | 8.8 | 0.6 | 0.0 | 23.4 | 17.0 | 22.7 | 0.0 | 11.6 | 0.0 | 4.1 | 8.6 | 16.6 | 30.1 | 0.5 | 20.7 | 0.0 | 7.8 | 0.4 |
| unet_convnn_fast | 0.1285 | 81.3 | 10.1 | 0.0 | 0.0 | 0.7 | 0.0 | 30.8 | 25.1 | 27.8 | 0.0 | 0.0 | 0.2 | 8.7 | 11.6 | 19.6 | 34.6 | 0.4 | 2.9 | 0.0 | 15.8 | 0.2 |
| unet_rep_cla_lv2_blk2 | 0.1285 | 80.5 | 2.3 | 0.0 | 0.1 | 0.3 | 0.0 | 28.2 | 25.2 | 25.7 | 0.0 | 0.2 | 0.0 | 12.6 | 4.4 | 21.1 | 37.9 | 0.8 | 14.9 | 0.0 | 15.6 | 0.0 |
| unet_convnn_sampled | 0.1276 | 81.4 | 16.8 | 0.0 | 0.0 | 0.1 | 0.0 | 24.9 | 28.0 | 26.8 | 0.0 | 0.1 | 0.0 | 12.0 | 4.5 | 16.4 | 39.0 | 0.0 | 1.4 | 0.2 | 16.4 | 0.0 |
| unet_mha | 0.1250 | 81.2 | 3.7 | 0.0 | 0.0 | 0.0 | 0.0 | 27.0 | 29.7 | 23.9 | 0.0 | 0.4 | 0.2 | 10.7 | 10.6 | 17.3 | 38.0 | 1.4 | 0.0 | 0.1 | 18.3 | 0.1 |
| unet_rep_mhla_lv2 | 0.1243 | 80.4 | 7.2 | 0.0 | 0.3 | 0.1 | 0.0 | 20.8 | 23.3 | 27.4 | 0.8 | 1.4 | 0.1 | 11.2 | 7.1 | 16.8 | 32.9 | 1.5 | 16.8 | 0.0 | 12.8 | 0.0 |
| unet_convnn | 0.1241 | 81.3 | 3.9 | 0.0 | 0.4 | 0.0 | 0.1 | 21.7 | 24.2 | 27.3 | 0.0 | 0.0 | 0.0 | 16.5 | 4.7 | 17.6 | 38.5 | 0.7 | 5.8 | 0.1 | 17.2 | 0.4 |
| unet_rep_kvt_lv2 | 0.1227 | 79.7 | 13.5 | 0.0 | 1.0 | 3.3 | 0.0 | 23.1 | 26.2 | 25.4 | 0.0 | 0.7 | 0.1 | 5.8 | 3.3 | 19.1 | 34.7 | 0.1 | 6.4 | 0.0 | 15.2 | 0.2 |
| unet_rep_mha_lv1 | 0.1174 | 80.3 | 2.7 | 0.0 | 0.2 | 0.0 | 0.0 | 27.0 | 23.8 | 22.7 | 0.0 | 0.0 | 0.5 | 14.6 | 1.5 | 13.3 | 34.1 | 0.4 | 10.0 | 0.0 | 15.6 | 0.0 |
| unet_kvt | 0.1173 | 80.9 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 | 24.6 | 25.0 | 26.7 | 0.0 | 0.0 | 0.0 | 13.1 | 3.2 | 15.2 | 36.1 | 0.1 | 0.3 | 0.0 | 20.7 | 0.0 |
| unet_512 | 0.1136 | 82.0 | 1.6 | 0.0 | 0.0 | 0.0 | 0.0 | 27.1 | 25.2 | 26.0 | 0.0 | 0.0 | 0.0 | 12.7 | 1.7 | 17.5 | 35.5 | 1.3 | 0.5 | 0.0 | 7.3 | 0.0 |
| unet_rep_mha_lv2 | 0.1042 | 79.0 | 5.9 | 0.0 | 0.0 | 0.0 | 0.0 | 15.0 | 16.5 | 23.5 | 0.0 | 0.0 | 0.0 | 7.7 | 3.1 | 12.4 | 30.1 | 0.6 | 17.6 | 0.0 | 7.3 | 0.1 |
| unet_rep_convnn_lv2 | 0.1009 | 79.3 | 4.5 | 0.0 | 0.7 | 0.0 | 0.0 | 23.2 | 15.3 | 23.2 | 0.0 | 0.3 | 0.1 | 7.6 | 2.7 | 11.2 | 30.2 | 1.0 | 7.4 | 0.0 | 4.6 | 0.7 |
| unet_rep_convnn_lv1 | 0.1009 | 78.6 | 3.3 | 0.0 | 0.0 | 0.1 | 0.0 | 21.7 | 19.7 | 22.7 | 0.0 | 0.0 | 0.0 | 5.0 | 0.2 | 14.7 | 28.8 | 0.7 | 7.9 | 0.2 | 8.0 | 0.4 |
| unet_rep_mhla_lv5 | 0.0959 | 73.6 | 21.7 | 0.0 | 3.2 | 4.9 | 0.2 | 13.0 | 7.5 | 9.8 | 0.0 | 8.9 | 5.1 | 1.4 | 6.5 | 6.0 | 21.0 | 1.9 | 6.2 | 0.7 | 7.8 | 2.1 |
| unet_rep_kvt_lv1 | 0.0953 | 78.6 | 2.4 | 0.0 | 0.0 | 0.0 | 0.0 | 18.4 | 20.5 | 21.9 | 0.0 | 0.0 | 0.0 | 9.9 | 0.1 | 12.1 | 28.1 | 0.0 | 1.0 | 0.0 | 7.0 | 0.0 |
| unet_rep_cla_lv5 | 0.0927 | 73.7 | 22.1 | 0.0 | 2.8 | 2.2 | 0.2 | 11.5 | 7.3 | 9.7 | 0.0 | 7.7 | 3.9 | 1.5 | 4.0 | 6.2 | 21.4 | 2.5 | 6.2 | 0.7 | 10.0 | 1.2 |
| unet_rep_convnn_sampled_lv1 | 0.0892 | 78.5 | 6.3 | 0.0 | 0.0 | 0.1 | 0.0 | 17.1 | 16.4 | 22.1 | 0.0 | 0.0 | 0.0 | 3.1 | 0.1 | 13.3 | 24.4 | 0.4 | 0.7 | 0.0 | 4.0 | 0.8 |
| unet_rep_mha_lv3_512 | 0.0881 | 75.2 | 16.6 | 0.0 | 2.7 | 0.2 | 0.0 | 13.8 | 1.6 | 19.9 | 0.0 | 8.3 | 0.0 | 1.4 | 3.8 | 2.7 | 26.4 | 0.1 | 12.0 | 0.0 | 0.3 | 0.1 |
| unet_rep_cla_lv5_512 | 0.0878 | 73.4 | 17.2 | 0.0 | 2.2 | 3.1 | 0.0 | 7.5 | 5.7 | 3.7 | 0.2 | 10.4 | 5.0 | 1.9 | 6.5 | 4.5 | 20.5 | 2.8 | 6.0 | 0.5 | 9.5 | 3.7 |
| unet_rep_none_lv3 | 0.0756 | 77.5 | 2.7 | 0.0 | 0.0 | 0.0 | 0.0 | 9.1 | 5.6 | 20.3 | 0.0 | 0.1 | 0.0 | 0.4 | 0.6 | 9.6 | 23.8 | 0.5 | 7.8 | 0.0 | 0.8 | 0.0 |
| unet_rep_none_lv5 | 0.0388 | 73.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 10. Failed runs

None recorded.

## 12. FLICK

FLICK configurations next to the default softmax, MHLA and CLA runs of the same model and placement (seed 0). sector1 = one global summary, sector2 = 2x2 regions, conv3-r8 = 3x3 input-dependent conv, static3 = learned 3x3 conv (control).

### CUB-200-2011

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | 256 | 0.9525 | 0.9175 | 26.4 | 7.6 | 0.20 | 1.9 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 256 | 0.9523 | 0.9171 | 26.4 | 7.7 | 0.20 | 1.9 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 256 | 0.9522 | 0.9170 | 26.5 | 9.0 | 0.22 | 1.9 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 256 | 0.9522 | 0.9170 | 26.5 | 8.4 | 0.21 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.9521 | 0.9169 | 26.4 | 8.4 | 0.21 | 1.9 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 256 | 0.9521 | 0.9169 | 26.5 | 9.2 | 0.22 | 1.9 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 256 | 0.9477 | 0.9093 | 28.3 | 8.1 | 0.27 | 3.0 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 256 | 0.9472 | 0.9084 | 29.3 | 9.1 | 0.30 | 4.0 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 256 | 0.9471 | 0.9081 | 29.3 | 8.8 | 0.29 | 3.3 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.9470 | 0.9080 | 28.8 | 8.0 | 0.28 | 3.3 |
| pspnet_rep_mha | pspnet | rep-mha | 256 | 0.9470 | 0.9080 | 28.8 | 7.3 | 0.26 | 3.0 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 256 | 0.9469 | 0.9079 | 29.3 | 9.2 | 0.30 | 3.4 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.9105 | 0.8456 | 11.8 | 9.3 | 0.23 | 1.8 |
| segformer_b1_mhla | segformer-b1 | mhla | 256 | 0.9097 | 0.8441 | 11.8 | 8.6 | 0.22 | 1.8 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 256 | 0.9056 | 0.8373 | 11.4 | 6.1 | 0.18 | 1.5 |
| segformer_b1_mha | segformer-b1 | mha | 256 | 0.9053 | 0.8367 | 13.7 | 7.9 | 0.21 | 1.6 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 256 | 0.9042 | 0.8348 | 12.6 | 9.8 | 0.25 | 1.9 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 256 | 0.9015 | 0.8302 | 12.6 | 12.0 | 0.27 | 4.7 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 256 | 0.8987 | 0.8255 | 12.6 | 12.1 | 0.28 | 1.9 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 512 | 0.9295 | 0.8780 | 11.8 | 9.2 | 0.55 | 3.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.9285 | 0.8762 | 11.8 | 10.0 | 0.58 | 3.5 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 512 | 0.9240 | 0.8686 | 12.6 | 10.6 | 0.68 | 3.5 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 512 | 0.9237 | 0.8681 | 11.4 | 8.6 | 0.57 | 2.9 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 512 | 0.9231 | 0.8670 | 12.6 | 12.1 | 0.73 | 17.2 |
| segformer_b1_mha_512 | segformer-b1 | mha | 512 | 0.9190 | 0.8600 | 13.7 | 8.1 | 0.52 | 2.9 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 512 | 0.9183 | 0.8588 | 12.6 | 12.1 | 0.72 | 3.5 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.9163 | 0.8554 | 20.4 | 16.9 | 0.39 | 2.9 |
| segformer_b2_mhla | segformer-b2 | mhla | 256 | 0.9148 | 0.8529 | 20.4 | 16.1 | 0.37 | 2.8 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 256 | 0.9108 | 0.8460 | 21.9 | 18.0 | 0.43 | 2.9 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 256 | 0.9097 | 0.8441 | 21.9 | 22.4 | 0.46 | 5.0 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 256 | 0.9096 | 0.8439 | 19.8 | 10.4 | 0.28 | 2.3 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 256 | 0.9066 | 0.8388 | 21.9 | 22.3 | 0.48 | 3.0 |
| segformer_b2_mha | segformer-b2 | mha | 256 | 0.9059 | 0.8377 | 24.7 | 14.2 | 0.34 | 2.3 |
| unet_cla | unet | cla | 256 | 0.9335 | 0.8849 | 43.7 | 4.8 | 0.38 | 4.8 |
| unet_mhla | unet | mhla | 256 | 0.9328 | 0.8836 | 43.7 | 4.7 | 0.38 | 4.8 |
| unet_flick_linear | unet | flick-sector1 | 256 | 0.9326 | 0.8833 | 44.7 | 5.2 | 0.39 | 4.8 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 256 | 0.9321 | 0.8824 | 44.7 | 5.5 | 0.41 | 4.9 |
| unet_flick_regional2 | unet | flick-sector2 | 256 | 0.9318 | 0.8820 | 44.7 | 5.4 | 0.39 | 4.8 |
| unet_flick_static3 | unet | flick-static3 | 256 | 0.9311 | 0.8807 | 42.2 | 4.8 | 0.38 | 4.7 |
| unet_mha | unet | mha | 256 | 0.9282 | 0.8757 | 43.7 | 4.4 | 0.38 | 4.7 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 256 | 0.9237 | 0.8681 | 28.7 | 7.5 | 0.46 | 5.6 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 256 | 0.9175 | 0.8576 | 35.8 | 11.1 | 0.60 | 6.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 256 | 0.9091 | 0.8429 | 32.7 | 8.6 | 0.46 | 6.2 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 256 | 0.9089 | 0.8424 | 32.7 | 7.2 | 0.44 | 5.7 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.9074 | 0.8401 | 32.7 | 9.0 | 0.47 | 6.3 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 256 | 0.9044 | 0.8349 | 35.8 | 11.4 | 0.55 | 6.5 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 256 | 0.8998 | 0.8272 | 35.8 | 9.5 | 0.52 | 6.4 |

### Oxford-IIIT Pet

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | 256 | 0.9789 | 0.9724 | 26.4 | 7.6 | 0.20 | 1.9 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 256 | 0.9788 | 0.9722 | 26.5 | 9.2 | 0.22 | 1.9 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 256 | 0.9786 | 0.9719 | 26.5 | 8.6 | 0.21 | 1.9 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 256 | 0.9785 | 0.9718 | 26.4 | 8.0 | 0.20 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.9781 | 0.9712 | 26.4 | 8.5 | 0.21 | 1.9 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 256 | 0.9780 | 0.9711 | 26.5 | 9.3 | 0.22 | 1.9 |
| pspnet_rep_mha | pspnet | rep-mha | 256 | 0.9788 | 0.9721 | 28.8 | 7.6 | 0.26 | 3.0 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.9785 | 0.9717 | 28.8 | 8.0 | 0.27 | 3.3 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 256 | 0.9785 | 0.9717 | 29.3 | 9.2 | 0.30 | 4.0 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 256 | 0.9782 | 0.9714 | 29.3 | 9.3 | 0.30 | 3.4 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 256 | 0.9779 | 0.9710 | 28.3 | 8.1 | 0.27 | 3.0 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 256 | 0.9779 | 0.9710 | 29.3 | 9.0 | 0.29 | 3.3 |
| segformer_b1_mhla | segformer-b1 | mhla | 256 | 0.9380 | 0.9193 | 11.8 | 8.8 | 0.22 | 1.8 |
| segformer_b1_mha | segformer-b1 | mha | 256 | 0.9343 | 0.9146 | 13.7 | 8.0 | 0.21 | 1.6 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.9339 | 0.9142 | 11.8 | 9.4 | 0.23 | 1.8 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 256 | 0.9305 | 0.9097 | 11.4 | 6.3 | 0.18 | 1.5 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 256 | 0.9235 | 0.9010 | 12.6 | 11.9 | 0.26 | 4.7 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 256 | 0.9235 | 0.9009 | 12.6 | 9.8 | 0.25 | 1.9 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 256 | 0.9216 | 0.8985 | 12.6 | 12.0 | 0.27 | 1.9 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 512 | 0.9474 | 0.9313 | 11.8 | 9.7 | 0.56 | 3.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.9458 | 0.9294 | 11.8 | 9.7 | 0.57 | 3.5 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 512 | 0.9430 | 0.9255 | 11.4 | 8.8 | 0.56 | 2.9 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 512 | 0.9406 | 0.9226 | 12.6 | 12.2 | 0.71 | 17.2 |
| segformer_b1_mha_512 | segformer-b1 | mha | 512 | 0.9373 | 0.9184 | 13.7 | 8.5 | 0.51 | 2.9 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 512 | 0.9359 | 0.9166 | 12.6 | 12.2 | 0.72 | 3.5 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 512 | 0.9358 | 0.9164 | 12.6 | 10.8 | 0.66 | 3.5 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.9413 | 0.9235 | 20.4 | 17.0 | 0.38 | 2.9 |
| segformer_b2_mhla | segformer-b2 | mhla | 256 | 0.9406 | 0.9227 | 20.4 | 16.2 | 0.36 | 2.8 |
| segformer_b2_mha | segformer-b2 | mha | 256 | 0.9367 | 0.9176 | 24.7 | 13.8 | 0.34 | 2.3 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 256 | 0.9349 | 0.9152 | 19.8 | 10.4 | 0.27 | 2.3 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 256 | 0.9312 | 0.9106 | 21.9 | 18.1 | 0.42 | 2.9 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 256 | 0.9305 | 0.9097 | 21.9 | 22.8 | 0.46 | 5.0 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 256 | 0.9238 | 0.9014 | 21.9 | 22.6 | 0.46 | 3.0 |
| unet_mhla | unet | mhla | 256 | 0.9525 | 0.9380 | 43.7 | 4.8 | 0.38 | 4.8 |
| unet_cla | unet | cla | 256 | 0.9517 | 0.9370 | 43.7 | 4.8 | 0.38 | 4.8 |
| unet_flick_linear | unet | flick-sector1 | 256 | 0.9509 | 0.9359 | 44.7 | 5.1 | 0.38 | 4.8 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 256 | 0.9507 | 0.9357 | 44.7 | 5.5 | 0.41 | 4.9 |
| unet_flick_regional2 | unet | flick-sector2 | 256 | 0.9486 | 0.9329 | 44.7 | 5.5 | 0.39 | 4.8 |
| unet_flick_static3 | unet | flick-static3 | 256 | 0.9480 | 0.9321 | 42.2 | 4.8 | 0.38 | 4.7 |
| unet_mha | unet | mha | 256 | 0.9445 | 0.9277 | 43.7 | 4.5 | 0.37 | 4.7 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 256 | 0.9435 | 0.9263 | 28.7 | 7.5 | 0.45 | 5.6 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 256 | 0.9406 | 0.9229 | 35.8 | 11.4 | 0.59 | 6.7 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 256 | 0.9324 | 0.9122 | 32.7 | 7.2 | 0.44 | 5.7 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.9318 | 0.9113 | 32.7 | 9.0 | 0.46 | 6.3 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 256 | 0.9290 | 0.9078 | 32.7 | 8.6 | 0.45 | 6.2 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 256 | 0.9282 | 0.9069 | 35.8 | 11.4 | 0.55 | 6.5 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 256 | 0.9275 | 0.9061 | 35.8 | 9.5 | 0.51 | 6.4 |

### Pascal VOC 2012 (val)

| config | model | attention | px | mIoU | fg IoU | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 256 | 0.7568 | - | 26.4 | 8.5 | 0.11 | 2.0 |
| deeplabv3plus_rep_flick_linear | deeplabv3plus | rep-flick-sector1 | 256 | 0.7550 | - | 26.5 | 8.7 | 0.11 | 2.0 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 256 | 0.7526 | - | 26.4 | 8.2 | 0.11 | 1.9 |
| deeplabv3plus_rep_flick_conv3 | deeplabv3plus | rep-flick-conv3-r8 | 256 | 0.7477 | - | 26.5 | 9.6 | 0.11 | 2.0 |
| deeplabv3plus_rep_flick_regional2 | deeplabv3plus | rep-flick-sector2 | 256 | 0.7459 | - | 26.5 | 9.2 | 0.11 | 2.0 |
| deeplabv3plus_rep_flick_static3 | deeplabv3plus | rep-flick-static3 | 256 | 0.7315 | - | 26.4 | 7.6 | 0.10 | 1.9 |
| pspnet_rep_cla | pspnet | rep-cla | 256 | 0.7556 | - | 28.8 | 8.1 | 0.14 | 3.4 |
| pspnet_rep_flick_linear | pspnet | rep-flick-sector1 | 256 | 0.7528 | - | 29.3 | 9.1 | 0.15 | 3.5 |
| pspnet_rep_mha | pspnet | rep-mha | 256 | 0.7511 | - | 28.8 | 7.5 | 0.14 | 3.2 |
| pspnet_rep_flick_conv3 | pspnet | rep-flick-conv3-r8 | 256 | 0.7453 | - | 29.3 | 9.8 | 0.16 | 4.0 |
| pspnet_rep_flick_regional2 | pspnet | rep-flick-sector2 | 256 | 0.7333 | - | 29.3 | 9.3 | 0.16 | 3.5 |
| pspnet_rep_flick_static3 | pspnet | rep-flick-static3 | 256 | 0.7072 | - | 28.3 | 8.4 | 0.14 | 3.1 |
| segformer_b1_flick_static3 | segformer-b1 | flick-static3 | 256 | 0.2589 | - | 11.4 | 6.2 | 0.09 | 1.7 |
| segformer_b1_cla | segformer-b1 | cla | 256 | 0.2487 | - | 11.8 | 9.7 | 0.12 | 2.0 |
| segformer_b1_mha | segformer-b1 | mha | 256 | 0.2401 | - | 13.7 | 8.2 | 0.11 | 1.7 |
| segformer_b1_mhla | segformer-b1 | mhla | 256 | 0.2299 | - | 11.8 | 8.8 | 0.11 | 2.0 |
| segformer_b1_flick_conv3 | segformer-b1 | flick-conv3-r8 | 256 | 0.2047 | - | 12.6 | 12.4 | 0.14 | 4.7 |
| segformer_b1_flick_regional2 | segformer-b1 | flick-sector2 | 256 | 0.1961 | - | 12.6 | 12.3 | 0.14 | 2.0 |
| segformer_b1_flick_linear | segformer-b1 | flick-sector1 | 256 | 0.1940 | - | 12.6 | 10.0 | 0.13 | 2.0 |
| segformer_b1_flick_static3_512 | segformer-b1 | flick-static3 | 512 | 0.2767 | - | 11.4 | 8.8 | 0.30 | 3.2 |
| segformer_b1_cla_512 | segformer-b1 | cla | 512 | 0.2697 | - | 11.8 | 10.1 | 0.31 | 3.8 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 512 | 0.2665 | - | 11.8 | 9.8 | 0.29 | 3.7 |
| segformer_b1_flick_conv3_512 | segformer-b1 | flick-conv3-r8 | 512 | 0.2419 | - | 12.6 | 12.4 | 0.37 | 17.4 |
| segformer_b1_mha_512 | segformer-b1 | mha | 512 | 0.2407 | - | 13.7 | 8.5 | 0.28 | 3.2 |
| segformer_b1_flick_linear_512 | segformer-b1 | flick-sector1 | 512 | 0.2107 | - | 12.6 | 11.0 | 0.35 | 3.8 |
| segformer_b1_flick_regional2_512 | segformer-b1 | flick-sector2 | 512 | 0.2085 | - | 12.6 | 12.5 | 0.38 | 3.8 |
| segformer_b2_flick_static3 | segformer-b2 | flick-static3 | 256 | 0.2634 | - | 19.8 | 10.8 | 0.14 | 2.4 |
| segformer_b2_cla | segformer-b2 | cla | 256 | 0.2590 | - | 20.4 | 17.1 | 0.20 | 3.0 |
| segformer_b2_mhla | segformer-b2 | mhla | 256 | 0.2545 | - | 20.4 | 16.3 | 0.19 | 3.0 |
| segformer_b2_mha | segformer-b2 | mha | 256 | 0.2436 | - | 24.7 | 14.4 | 0.17 | 2.5 |
| segformer_b2_flick_regional2 | segformer-b2 | flick-sector2 | 256 | 0.2294 | - | 21.9 | 23.4 | 0.24 | 3.1 |
| segformer_b2_flick_linear | segformer-b2 | flick-sector1 | 256 | 0.2144 | - | 21.9 | 18.4 | 0.22 | 3.1 |
| segformer_b2_flick_conv3 | segformer-b2 | flick-conv3-r8 | 256 | 0.2098 | - | 21.9 | 23.2 | 0.24 | 5.1 |
| unet_mhla | unet | mhla | 256 | 0.1934 | - | 43.7 | 5.0 | 0.19 | 4.8 |
| unet_flick_linear | unet | flick-sector1 | 256 | 0.1624 | - | 44.7 | 5.4 | 0.20 | 4.8 |
| unet_flick_static3 | unet | flick-static3 | 256 | 0.1586 | - | 42.2 | 5.0 | 0.19 | 4.7 |
| unet_flick_regional2 | unet | flick-sector2 | 256 | 0.1568 | - | 44.7 | 5.7 | 0.20 | 4.8 |
| unet_flick_conv3 | unet | flick-conv3-r8 | 256 | 0.1528 | - | 44.7 | 5.8 | 0.21 | 4.9 |
| unet_cla | unet | cla | 256 | 0.1487 | - | 43.7 | 5.1 | 0.20 | 4.8 |
| unet_mha | unet | mha | 256 | 0.1250 | - | 43.7 | 4.7 | 0.19 | 4.7 |
| unet_rep_lv2_flick_conv3 | unet | rep-flick-conv3-r8-lv2 | 256 | 0.1877 | - | 35.8 | 11.4 | 0.30 | 6.8 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 256 | 0.1701 | - | 32.7 | 9.4 | 0.24 | 6.4 |
| unet_rep_lv2_flick_regional2 | unet | rep-flick-sector2-lv2 | 256 | 0.1370 | - | 35.8 | 11.7 | 0.28 | 6.5 |
| unet_rep_lv2_flick_linear | unet | rep-flick-sector1-lv2 | 256 | 0.1338 | - | 35.8 | 9.8 | 0.26 | 6.4 |
| unet_rep_lv2_flick_static3 | unet | rep-flick-static3-lv2 | 256 | 0.1325 | - | 28.7 | 7.3 | 0.23 | 5.6 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 256 | 0.1243 | - | 32.7 | 8.6 | 0.23 | 6.3 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 256 | 0.1042 | - | 32.7 | 7.3 | 0.22 | 5.7 |

## 13. Seeds

Test mIoU, mean and sample standard deviation over seeds.

### CUB-200-2011

| config | seeds | mIoU | per seed |
|---|---|---|---|
| pspnet_rep_flick_static3 | 3 | 0.9476 ± 0.0001 | 0.9477, 0.9475, 0.9476 |
| pspnet | 3 | 0.9475 ± 0.0001 | 0.9476, 0.9474, 0.9475 |
| pspnet_rep_flick_conv3 | 3 | 0.9473 ± 0.0000 | 0.9472, 0.9473, 0.9473 |
| pspnet_rep_mha | 3 | 0.9472 ± 0.0002 | 0.9470, 0.9474, 0.9472 |
| pspnet_rep_flick_linear | 3 | 0.9471 ± 0.0000 | 0.9471, 0.9471, 0.9471 |
| pspnet_rep_flick_regional2 | 3 | 0.9471 ± 0.0001 | 0.9469, 0.9471, 0.9471 |
| pspnet_rep_cla | 3 | 0.9470 ± 0.0003 | 0.9470, 0.9473, 0.9467 |
| segformer_b2_cla | 3 | 0.9159 ± 0.0013 | 0.9163, 0.9169, 0.9144 |
| segformer_b2_flick_linear | 3 | 0.9102 ± 0.0007 | 0.9108, 0.9104, 0.9094 |
| segformer_b2_flick_static3 | 3 | 0.9100 ± 0.0004 | 0.9096, 0.9102, 0.9103 |
| segformer_b2_mha | 3 | 0.9094 ± 0.0033 | 0.9059, 0.9124, 0.9098 |
| segformer_b2_flick_conv3 | 3 | 0.9085 ± 0.0029 | 0.9097, 0.9106, 0.9052 |
| segformer_b2_flick_regional2 | 3 | 0.9048 ± 0.0031 | 0.9066, 0.9067, 0.9013 |

### Oxford-IIIT Pet

| config | seeds | mIoU | per seed |
|---|---|---|---|
| pspnet_rep_mha | 3 | 0.9789 ± 0.0002 | 0.9788, 0.9788, 0.9791 |
| pspnet | 3 | 0.9788 ± 0.0004 | 0.9789, 0.9784, 0.9792 |
| pspnet_rep_cla | 3 | 0.9787 ± 0.0005 | 0.9785, 0.9784, 0.9793 |
| pspnet_rep_flick_conv3 | 3 | 0.9785 ± 0.0005 | 0.9785, 0.9780, 0.9791 |
| pspnet_rep_flick_regional2 | 3 | 0.9783 ± 0.0002 | 0.9782, 0.9783, 0.9786 |
| pspnet_rep_flick_static3 | 3 | 0.9783 ± 0.0003 | 0.9779, 0.9785, 0.9783 |
| pspnet_rep_flick_linear | 3 | 0.9782 ± 0.0003 | 0.9779, 0.9783, 0.9785 |
| segformer_b2_cla | 3 | 0.9418 ± 0.0005 | 0.9413, 0.9423, 0.9418 |
| segformer_b2_mha | 3 | 0.9393 ± 0.0023 | 0.9367, 0.9399, 0.9412 |
| segformer_b2_flick_static3 | 3 | 0.9327 ± 0.0019 | 0.9349, 0.9316, 0.9316 |
| segformer_b2_flick_conv3 | 3 | 0.9315 ± 0.0017 | 0.9305, 0.9306, 0.9334 |
| segformer_b2_flick_linear | 3 | 0.9315 ± 0.0019 | 0.9312, 0.9335, 0.9297 |
| segformer_b2_flick_regional2 | 3 | 0.9237 ± 0.0031 | 0.9238, 0.9268, 0.9206 |

### Pascal VOC 2012 (val)

| config | seeds | mIoU | per seed |
|---|---|---|---|
| pspnet_rep_mha | 3 | 0.7530 ± 0.0072 | 0.7511, 0.7609, 0.7469 |
| pspnet_rep_cla | 3 | 0.7511 ± 0.0039 | 0.7556, 0.7483, 0.7495 |
| pspnet_rep_flick_linear | 3 | 0.7510 ± 0.0027 | 0.7528, 0.7522, 0.7479 |
| pspnet_rep_flick_conv3 | 3 | 0.7444 ± 0.0022 | 0.7453, 0.7461, 0.7420 |
| pspnet | 3 | 0.7431 ± 0.0074 | 0.7346, 0.7479, 0.7468 |
| pspnet_rep_flick_regional2 | 3 | 0.7393 ± 0.0057 | 0.7333, 0.7400, 0.7447 |
| pspnet_rep_flick_static3 | 3 | 0.7049 ± 0.0035 | 0.7072, 0.7066, 0.7008 |
| segformer_b2_flick_static3 | 3 | 0.2731 ± 0.0124 | 0.2634, 0.2690, 0.2871 |
| segformer_b2_cla | 3 | 0.2606 ± 0.0062 | 0.2590, 0.2555, 0.2675 |
| segformer_b2_mha | 3 | 0.2497 ± 0.0060 | 0.2436, 0.2499, 0.2556 |
| segformer_b2_flick_linear | 3 | 0.2174 ± 0.0088 | 0.2144, 0.2274, 0.2106 |
| segformer_b2_flick_regional2 | 3 | 0.2091 ± 0.0248 | 0.2294, 0.2163, 0.1815 |
| segformer_b2_flick_conv3 | 3 | 0.2079 ± 0.0061 | 0.2098, 0.2130, 0.2011 |

## 11. Visualizations

Columns: test images. Rows: image, prediction, ground truth.

### CUB-200-2011

**deeplabv3plus_rep_flick_static3**: deeplabv3plus [rep-flick-static3], mIoU 0.9525

![deeplabv3plus_rep_flick_static3](../cub/deeplabv3plus_rep_flick_static3/vis_test.png)

**deeplabv3plus_rep_mha**: deeplabv3plus [rep-mha], mIoU 0.9523

![deeplabv3plus_rep_mha](../cub/deeplabv3plus_rep_mha/vis_test.png)

**deeplabv3plus_rep_flick_regional2**: deeplabv3plus [rep-flick-sector2], mIoU 0.9522

![deeplabv3plus_rep_flick_regional2](../cub/deeplabv3plus_rep_flick_regional2/vis_test.png)

**deeplabv3plus_rep_flick_linear**: deeplabv3plus [rep-flick-sector1], mIoU 0.9522

![deeplabv3plus_rep_flick_linear](../cub/deeplabv3plus_rep_flick_linear/vis_test.png)

**deeplabv3plus_rep_cla**: deeplabv3plus [rep-cla], mIoU 0.9521

![deeplabv3plus_rep_cla](../cub/deeplabv3plus_rep_cla/vis_test.png)

**deeplabv3plus_rep_flick_conv3**: deeplabv3plus [rep-flick-conv3-r8], mIoU 0.9521

![deeplabv3plus_rep_flick_conv3](../cub/deeplabv3plus_rep_flick_conv3/vis_test.png)

**deeplabv3plus_rep_convnn**: deeplabv3plus [rep-convnn-k9-depthwise], mIoU 0.9517

![deeplabv3plus_rep_convnn](../cub/deeplabv3plus_rep_convnn/vis_test.png)

**deeplabv3plus_rep_none**: deeplabv3plus [rep-none], mIoU 0.9517

![deeplabv3plus_rep_none](../cub/deeplabv3plus_rep_none/vis_test.png)

**deeplabv3plus**: deeplabv3plus [none], mIoU 0.9516

![deeplabv3plus](../cub/deeplabv3plus/vis_test.png)

**segnet**: segnet [none], mIoU 0.9514

![segnet](../cub/segnet/vis_test.png)

**deeplabv3plus_mha**: deeplabv3plus [mha], mIoU 0.9513

![deeplabv3plus_mha](../cub/deeplabv3plus_mha/vis_test.png)

**deeplabv3plus_cla**: deeplabv3plus [cla], mIoU 0.9508

![deeplabv3plus_cla](../cub/deeplabv3plus_cla/vis_test.png)

**pspnet_cla**: pspnet [cla], mIoU 0.9484

![pspnet_cla](../cub/pspnet_cla/vis_test.png)

**pspnet_mha**: pspnet [mha], mIoU 0.9482

![pspnet_mha](../cub/pspnet_mha/vis_test.png)

**pspnet_rep_flick_static3**: pspnet [rep-flick-static3], mIoU 0.9477

![pspnet_rep_flick_static3](../cub/pspnet_rep_flick_static3/vis_test.png)

**pspnet_rep_flick_static3_s2**: pspnet [rep-flick-static3], mIoU 0.9476

![pspnet_rep_flick_static3_s2](../cub/pspnet_rep_flick_static3_s2/vis_test.png)

**pspnet**: pspnet [none], mIoU 0.9476

![pspnet](../cub/pspnet/vis_test.png)

**pspnet_s2**: pspnet [none], mIoU 0.9475

![pspnet_s2](../cub/pspnet_s2/vis_test.png)

**pspnet_rep_flick_static3_s1**: pspnet [rep-flick-static3], mIoU 0.9475

![pspnet_rep_flick_static3_s1](../cub/pspnet_rep_flick_static3_s1/vis_test.png)

**pspnet_s1**: pspnet [none], mIoU 0.9474

![pspnet_s1](../cub/pspnet_s1/vis_test.png)

**pspnet_rep_mha_s1**: pspnet [rep-mha], mIoU 0.9474

![pspnet_rep_mha_s1](../cub/pspnet_rep_mha_s1/vis_test.png)

**pspnet_rep_cla_s1**: pspnet [rep-cla], mIoU 0.9473

![pspnet_rep_cla_s1](../cub/pspnet_rep_cla_s1/vis_test.png)

**pspnet_rep_flick_conv3_s1**: pspnet [rep-flick-conv3-r8], mIoU 0.9473

![pspnet_rep_flick_conv3_s1](../cub/pspnet_rep_flick_conv3_s1/vis_test.png)

**pspnet_rep_flick_conv3_s2**: pspnet [rep-flick-conv3-r8], mIoU 0.9473

![pspnet_rep_flick_conv3_s2](../cub/pspnet_rep_flick_conv3_s2/vis_test.png)

**pspnet_rep_flick_conv3**: pspnet [rep-flick-conv3-r8], mIoU 0.9472

![pspnet_rep_flick_conv3](../cub/pspnet_rep_flick_conv3/vis_test.png)

**pspnet_rep_mha_s2**: pspnet [rep-mha], mIoU 0.9472

![pspnet_rep_mha_s2](../cub/pspnet_rep_mha_s2/vis_test.png)

**pspnet_rep_flick_regional2_s1**: pspnet [rep-flick-sector2], mIoU 0.9471

![pspnet_rep_flick_regional2_s1](../cub/pspnet_rep_flick_regional2_s1/vis_test.png)

**pspnet_rep_flick_linear_s1**: pspnet [rep-flick-sector1], mIoU 0.9471

![pspnet_rep_flick_linear_s1](../cub/pspnet_rep_flick_linear_s1/vis_test.png)

**pspnet_rep_flick_regional2_s2**: pspnet [rep-flick-sector2], mIoU 0.9471

![pspnet_rep_flick_regional2_s2](../cub/pspnet_rep_flick_regional2_s2/vis_test.png)

**pspnet_rep_flick_linear_s2**: pspnet [rep-flick-sector1], mIoU 0.9471

![pspnet_rep_flick_linear_s2](../cub/pspnet_rep_flick_linear_s2/vis_test.png)

**pspnet_rep_flick_linear**: pspnet [rep-flick-sector1], mIoU 0.9471

![pspnet_rep_flick_linear](../cub/pspnet_rep_flick_linear/vis_test.png)

**pspnet_rep_cla**: pspnet [rep-cla], mIoU 0.9470

![pspnet_rep_cla](../cub/pspnet_rep_cla/vis_test.png)

**pspnet_rep_mha**: pspnet [rep-mha], mIoU 0.9470

![pspnet_rep_mha](../cub/pspnet_rep_mha/vis_test.png)

**pspnet_rep_flick_regional2**: pspnet [rep-flick-sector2], mIoU 0.9469

![pspnet_rep_flick_regional2](../cub/pspnet_rep_flick_regional2/vis_test.png)

**pspnet_rep_cla_s2**: pspnet [rep-cla], mIoU 0.9467

![pspnet_rep_cla_s2](../cub/pspnet_rep_cla_s2/vis_test.png)

**pspnet_rep_none**: pspnet [rep-none], mIoU 0.9467

![pspnet_rep_none](../cub/pspnet_rep_none/vis_test.png)

**fcn8s**: fcn8s [none], mIoU 0.9427

![fcn8s](../cub/fcn8s/vis_test.png)

**unet_cla**: unet [cla], mIoU 0.9335

![unet_cla](../cub/unet_cla/vis_test.png)

**unet_mhla**: unet [mhla], mIoU 0.9328

![unet_mhla](../cub/unet_mhla/vis_test.png)

**unet_cla_lv3**: unet [cla-lv3], mIoU 0.9327

![unet_cla_lv3](../cub/unet_cla_lv3/vis_test.png)

**unet_mhla_lv3**: unet [mhla-lv3], mIoU 0.9326

![unet_mhla_lv3](../cub/unet_mhla_lv3/vis_test.png)

**unet_flick_linear**: unet [flick-sector1], mIoU 0.9326

![unet_flick_linear](../cub/unet_flick_linear/vis_test.png)

**unet_flick_conv3**: unet [flick-conv3-r8], mIoU 0.9321

![unet_flick_conv3](../cub/unet_flick_conv3/vis_test.png)

**unet_flick_regional2**: unet [flick-sector2], mIoU 0.9318

![unet_flick_regional2](../cub/unet_flick_regional2/vis_test.png)

**unet_flick_static3**: unet [flick-static3], mIoU 0.9311

![unet_flick_static3](../cub/unet_flick_static3/vis_test.png)

**unet_mha_lv3**: unet [mha-lv3], mIoU 0.9296

![unet_mha_lv3](../cub/unet_mha_lv3/vis_test.png)

**segformer_b1_mhla_512**: segformer-b1 [mhla], mIoU 0.9295

![segformer_b1_mhla_512](../cub/segformer_b1_mhla_512/vis_test.png)

**segformer_b1_cla_512**: segformer-b1 [cla], mIoU 0.9285

![segformer_b1_cla_512](../cub/segformer_b1_cla_512/vis_test.png)

**unet_convnn_fast**: unet [convnn-fast-k9-depthwise], mIoU 0.9283

![unet_convnn_fast](../cub/unet_convnn_fast/vis_test.png)

**unet_mha**: unet [mha], mIoU 0.9282

![unet_mha](../cub/unet_mha/vis_test.png)

**unet_kvt**: unet [kvt-top64], mIoU 0.9281

![unet_kvt](../cub/unet_kvt/vis_test.png)

**unet_convnn**: unet [convnn-k9-depthwise], mIoU 0.9280

![unet_convnn](../cub/unet_convnn/vis_test.png)

**unet_rep_cla_lv2_loc3**: unet [rep-cla-loc3-lv2], mIoU 0.9280

![unet_rep_cla_lv2_loc3](../cub/unet_rep_cla_lv2_loc3/vis_test.png)

**unet_convnn_sampled**: unet [convnn-sampled-k9-depthwise-random64], mIoU 0.9261

![unet_convnn_sampled](../cub/unet_convnn_sampled/vis_test.png)

**unet_rep_cla_lv1**: unet [rep-cla], mIoU 0.9261

![unet_rep_cla_lv1](../cub/unet_rep_cla_lv1/vis_test.png)

**unet_rep_mhla_lv1**: unet [rep-mhla], mIoU 0.9261

![unet_rep_mhla_lv1](../cub/unet_rep_mhla_lv1/vis_test.png)

**unet**: unet [none], mIoU 0.9259

![unet](../cub/unet/vis_test.png)

**unet_rep_cla_lv2_blk2_loc3**: unet [rep-cla-blk2-loc3-lv2], mIoU 0.9259

![unet_rep_cla_lv2_blk2_loc3](../cub/unet_rep_cla_lv2_blk2_loc3/vis_test.png)

**segformer_b1_flick_linear_512**: segformer-b1 [flick-sector1], mIoU 0.9240

![segformer_b1_flick_linear_512](../cub/segformer_b1_flick_linear_512/vis_test.png)

**unet_rep_lv2_flick_static3**: unet [rep-flick-static3-lv2], mIoU 0.9237

![unet_rep_lv2_flick_static3](../cub/unet_rep_lv2_flick_static3/vis_test.png)

**segformer_b1_flick_static3_512**: segformer-b1 [flick-static3], mIoU 0.9237

![segformer_b1_flick_static3_512](../cub/segformer_b1_flick_static3_512/vis_test.png)

**segformer_b1_flick_conv3_512**: segformer-b1 [flick-conv3-r8], mIoU 0.9231

![segformer_b1_flick_conv3_512](../cub/segformer_b1_flick_conv3_512/vis_test.png)

**segformer_b1_mha_512**: segformer-b1 [mha], mIoU 0.9190

![segformer_b1_mha_512](../cub/segformer_b1_mha_512/vis_test.png)

**segformer_b1_flick_regional2_512**: segformer-b1 [flick-sector2], mIoU 0.9183

![segformer_b1_flick_regional2_512](../cub/segformer_b1_flick_regional2_512/vis_test.png)

**unet_rep_kvt_lv1**: unet [rep-kvt-top64], mIoU 0.9181

![unet_rep_kvt_lv1](../cub/unet_rep_kvt_lv1/vis_test.png)

**unet_rep_lv2_flick_conv3**: unet [rep-flick-conv3-r8-lv2], mIoU 0.9175

![unet_rep_lv2_flick_conv3](../cub/unet_rep_lv2_flick_conv3/vis_test.png)

**segformer_b2_cla_s1**: segformer-b2 [cla], mIoU 0.9169

![segformer_b2_cla_s1](../cub/segformer_b2_cla_s1/vis_test.png)

**segformer_b2_cla**: segformer-b2 [cla], mIoU 0.9163

![segformer_b2_cla](../cub/segformer_b2_cla/vis_test.png)

**unet_rep_mha_lv1**: unet [rep-mha], mIoU 0.9162

![unet_rep_mha_lv1](../cub/unet_rep_mha_lv1/vis_test.png)

**segformer_b2_mhla**: segformer-b2 [mhla], mIoU 0.9148

![segformer_b2_mhla](../cub/segformer_b2_mhla/vis_test.png)

**segformer_b2_cla_s2**: segformer-b2 [cla], mIoU 0.9144

![segformer_b2_cla_s2](../cub/segformer_b2_cla_s2/vis_test.png)

**segformer_b1_cla_softmax**: segformer-b1 [cla-softmax], mIoU 0.9143

![segformer_b1_cla_softmax](../cub/segformer_b1_cla_softmax/vis_test.png)

**segformer_b1_cla_relu**: segformer-b1 [cla-relu], mIoU 0.9141

![segformer_b1_cla_relu](../cub/segformer_b1_cla_relu/vis_test.png)

**unet_rep_none_lv1**: unet [rep-none], mIoU 0.9139

![unet_rep_none_lv1](../cub/unet_rep_none_lv1/vis_test.png)

**segformer_b2_mha_s1**: segformer-b2 [mha], mIoU 0.9124

![segformer_b2_mha_s1](../cub/segformer_b2_mha_s1/vis_test.png)

**segformer_b1_cla_focused**: segformer-b1 [cla-focused], mIoU 0.9124

![segformer_b1_cla_focused](../cub/segformer_b1_cla_focused/vis_test.png)

**segformer_b1_cla_convbackend**: segformer-b1 [cla-convbk], mIoU 0.9122

![segformer_b1_cla_convbackend](../cub/segformer_b1_cla_convbackend/vis_test.png)

**segformer_b1_cla_blk4**: segformer-b1 [cla-blk4], mIoU 0.9115

![segformer_b1_cla_blk4](../cub/segformer_b1_cla_blk4/vis_test.png)

**unet_rep_cla_lv2_blk2**: unet [rep-cla-blk2-lv2], mIoU 0.9111

![unet_rep_cla_lv2_blk2](../cub/unet_rep_cla_lv2_blk2/vis_test.png)

**unet_rep_cla_lv2_softmax**: unet [rep-cla-softmax-lv2], mIoU 0.9111

![unet_rep_cla_lv2_softmax](../cub/unet_rep_cla_lv2_softmax/vis_test.png)

**segformer_b2_flick_linear**: segformer-b2 [flick-sector1], mIoU 0.9108

![segformer_b2_flick_linear](../cub/segformer_b2_flick_linear/vis_test.png)

**segformer_b1_cla_loc3**: segformer-b1 [cla-loc3], mIoU 0.9107

![segformer_b1_cla_loc3](../cub/segformer_b1_cla_loc3/vis_test.png)

**segformer_b2_flick_conv3_s1**: segformer-b2 [flick-conv3-r8], mIoU 0.9106

![segformer_b2_flick_conv3_s1](../cub/segformer_b2_flick_conv3_s1/vis_test.png)

**segformer_b1_cla**: segformer-b1 [cla], mIoU 0.9105

![segformer_b1_cla](../cub/segformer_b1_cla/vis_test.png)

**segformer_b2_flick_linear_s1**: segformer-b2 [flick-sector1], mIoU 0.9104

![segformer_b2_flick_linear_s1](../cub/segformer_b2_flick_linear_s1/vis_test.png)

**segformer_b2_flick_static3_s2**: segformer-b2 [flick-static3], mIoU 0.9103

![segformer_b2_flick_static3_s2](../cub/segformer_b2_flick_static3_s2/vis_test.png)

**segformer_b2_flick_static3_s1**: segformer-b2 [flick-static3], mIoU 0.9102

![segformer_b2_flick_static3_s1](../cub/segformer_b2_flick_static3_s1/vis_test.png)

**segformer_b2_mha_s2**: segformer-b2 [mha], mIoU 0.9098

![segformer_b2_mha_s2](../cub/segformer_b2_mha_s2/vis_test.png)

**segformer_b2_flick_conv3**: segformer-b2 [flick-conv3-r8], mIoU 0.9097

![segformer_b2_flick_conv3](../cub/segformer_b2_flick_conv3/vis_test.png)

**segformer_b1_mhla**: segformer-b1 [mhla], mIoU 0.9097

![segformer_b1_mhla](../cub/segformer_b1_mhla/vis_test.png)

**segformer_b2_flick_static3**: segformer-b2 [flick-static3], mIoU 0.9096

![segformer_b2_flick_static3](../cub/segformer_b2_flick_static3/vis_test.png)

**segformer_b1_cla_blk2**: segformer-b1 [cla-blk2], mIoU 0.9096

![segformer_b1_cla_blk2](../cub/segformer_b1_cla_blk2/vis_test.png)

**segformer_b1_cla_kv2**: segformer-b1 [cla-kv2], mIoU 0.9094

![segformer_b1_cla_kv2](../cub/segformer_b1_cla_kv2/vis_test.png)

**segformer_b2_flick_linear_s2**: segformer-b2 [flick-sector1], mIoU 0.9094

![segformer_b2_flick_linear_s2](../cub/segformer_b2_flick_linear_s2/vis_test.png)

**unet_rep_mhla_lv2**: unet [rep-mhla-lv2], mIoU 0.9091

![unet_rep_mhla_lv2](../cub/unet_rep_mhla_lv2/vis_test.png)

**unet_rep_mha_lv2**: unet [rep-mha-lv2], mIoU 0.9089

![unet_rep_mha_lv2](../cub/unet_rep_mha_lv2/vis_test.png)

**segformer_b1_cla_blk2_loc3**: segformer-b1 [cla-blk2-loc3], mIoU 0.9081

![segformer_b1_cla_blk2_loc3](../cub/segformer_b1_cla_blk2_loc3/vis_test.png)

**unet_rep_cla_lv2**: unet [rep-cla-lv2], mIoU 0.9074

![unet_rep_cla_lv2](../cub/unet_rep_cla_lv2/vis_test.png)

**unet_rep_cla_lv2_relu**: unet [rep-cla-relu-lv2], mIoU 0.9070

![unet_rep_cla_lv2_relu](../cub/unet_rep_cla_lv2_relu/vis_test.png)

**segformer_b2_flick_regional2_s1**: segformer-b2 [flick-sector2], mIoU 0.9067

![segformer_b2_flick_regional2_s1](../cub/segformer_b2_flick_regional2_s1/vis_test.png)

**segformer_b2_flick_regional2**: segformer-b2 [flick-sector2], mIoU 0.9066

![segformer_b2_flick_regional2](../cub/segformer_b2_flick_regional2/vis_test.png)

**segformer_b2_mha**: segformer-b2 [mha], mIoU 0.9059

![segformer_b2_mha](../cub/segformer_b2_mha/vis_test.png)

**segformer_b1_flick_static3**: segformer-b1 [flick-static3], mIoU 0.9056

![segformer_b1_flick_static3](../cub/segformer_b1_flick_static3/vis_test.png)

**unet_rep_cla_lv2_hd32**: unet [rep-cla-hd32-lv2], mIoU 0.9054

![unet_rep_cla_lv2_hd32](../cub/unet_rep_cla_lv2_hd32/vis_test.png)

**segformer_b1_mha**: segformer-b1 [mha], mIoU 0.9053

![segformer_b1_mha](../cub/segformer_b1_mha/vis_test.png)

**segformer_b2_flick_conv3_s2**: segformer-b2 [flick-conv3-r8], mIoU 0.9052

![segformer_b2_flick_conv3_s2](../cub/segformer_b2_flick_conv3_s2/vis_test.png)

**unet_rep_cla_lv2_d1**: unet [rep-cla-d1-lv2], mIoU 0.9051

![unet_rep_cla_lv2_d1](../cub/unet_rep_cla_lv2_d1/vis_test.png)

**unet_rep_lv2_flick_regional2**: unet [rep-flick-sector2-lv2], mIoU 0.9044

![unet_rep_lv2_flick_regional2](../cub/unet_rep_lv2_flick_regional2/vis_test.png)

**unet_512**: unet [none], mIoU 0.9043

![unet_512](../cub/unet_512/vis_test.png)

**segformer_b1_flick_linear**: segformer-b1 [flick-sector1], mIoU 0.9042

![segformer_b1_flick_linear](../cub/segformer_b1_flick_linear/vis_test.png)

**segformer_b1_flick_conv3**: segformer-b1 [flick-conv3-r8], mIoU 0.9015

![segformer_b1_flick_conv3](../cub/segformer_b1_flick_conv3/vis_test.png)

**segformer_b2_flick_regional2_s2**: segformer-b2 [flick-sector2], mIoU 0.9013

![segformer_b2_flick_regional2_s2](../cub/segformer_b2_flick_regional2_s2/vis_test.png)

**unet_rep_lv2_flick_linear**: unet [rep-flick-sector1-lv2], mIoU 0.8998

![unet_rep_lv2_flick_linear](../cub/unet_rep_lv2_flick_linear/vis_test.png)

**segformer_b1_flick_regional2**: segformer-b1 [flick-sector2], mIoU 0.8987

![segformer_b1_flick_regional2](../cub/segformer_b1_flick_regional2/vis_test.png)

**segformer_b0_convnn**: segformer-b0 [convnn-k9-depthwise], mIoU 0.8984

![segformer_b0_convnn](../cub/segformer_b0_convnn/vis_test.png)

**segformer_b0_mha**: segformer-b0 [mha], mIoU 0.8984

![segformer_b0_mha](../cub/segformer_b0_mha/vis_test.png)

**unet_rep_convnn_sampled_lv1**: unet [rep-convnn-sampled-k9-depthwise-random64], mIoU 0.8967

![unet_rep_convnn_sampled_lv1](../cub/unet_rep_convnn_sampled_lv1/vis_test.png)

**segformer_b0_kvt**: segformer-b0 [kvt-top64], mIoU 0.8967

![segformer_b0_kvt](../cub/segformer_b0_kvt/vis_test.png)

**unet_rep_kvt_lv2**: unet [rep-kvt-top64-lv2], mIoU 0.8964

![unet_rep_kvt_lv2](../cub/unet_rep_kvt_lv2/vis_test.png)

**segformer_b0_cla**: segformer-b0 [cla], mIoU 0.8944

![segformer_b0_cla](../cub/segformer_b0_cla/vis_test.png)

**segformer_b0_mhla**: segformer-b0 [mhla], mIoU 0.8924

![segformer_b0_mhla](../cub/segformer_b0_mhla/vis_test.png)

**unet_rep_mha_lv3**: unet [rep-mha-lv3], mIoU 0.8889

![unet_rep_mha_lv3](../cub/unet_rep_mha_lv3/vis_test.png)

**unet_rep_cla_lv3**: unet [rep-cla-lv3], mIoU 0.8841

![unet_rep_cla_lv3](../cub/unet_rep_cla_lv3/vis_test.png)

**unet_rep_mhla_lv3**: unet [rep-mhla-lv3], mIoU 0.8827

![unet_rep_mhla_lv3](../cub/unet_rep_mhla_lv3/vis_test.png)

**unet_rep_mha_lv3_512**: unet [rep-mha-lv3], mIoU 0.8742

![unet_rep_mha_lv3_512](../cub/unet_rep_mha_lv3_512/vis_test.png)

**unet_rep_convnn_lv1**: unet [rep-convnn-k9-depthwise], mIoU 0.8731

![unet_rep_convnn_lv1](../cub/unet_rep_convnn_lv1/vis_test.png)

**unet_rep_cla_lv3_512**: unet [rep-cla-lv3], mIoU 0.8685

![unet_rep_cla_lv3_512](../cub/unet_rep_cla_lv3_512/vis_test.png)

**unet_rep_none_lv2**: unet [rep-none-lv2], mIoU 0.8670

![unet_rep_none_lv2](../cub/unet_rep_none_lv2/vis_test.png)

**unet_rep_convnn_lv2**: unet [rep-convnn-k9-depthwise-lv2], mIoU 0.8528

![unet_rep_convnn_lv2](../cub/unet_rep_convnn_lv2/vis_test.png)

**unet_rep_none_lv3**: unet [rep-none-lv3], mIoU 0.7918

![unet_rep_none_lv3](../cub/unet_rep_none_lv3/vis_test.png)

**unet_rep_cla_lv5**: unet [rep-cla-lv5], mIoU 0.7809

![unet_rep_cla_lv5](../cub/unet_rep_cla_lv5/vis_test.png)

**unet_rep_mhla_lv5**: unet [rep-mhla-lv5], mIoU 0.7742

![unet_rep_mhla_lv5](../cub/unet_rep_mhla_lv5/vis_test.png)

**unet_rep_cla_lv5_512**: unet [rep-cla-lv5], mIoU 0.7493

![unet_rep_cla_lv5_512](../cub/unet_rep_cla_lv5_512/vis_test.png)

**unet_rep_none_lv5**: unet [rep-none-lv5], mIoU 0.6379

![unet_rep_none_lv5](../cub/unet_rep_none_lv5/vis_test.png)

### Oxford-IIIT Pet

**pspnet_rep_cla_s2**: pspnet [rep-cla], mIoU 0.9793

![pspnet_rep_cla_s2](../pets/pspnet_rep_cla_s2/vis_test.png)

**pspnet_s2**: pspnet [none], mIoU 0.9792

![pspnet_s2](../pets/pspnet_s2/vis_test.png)

**pspnet_rep_mha_s2**: pspnet [rep-mha], mIoU 0.9791

![pspnet_rep_mha_s2](../pets/pspnet_rep_mha_s2/vis_test.png)

**pspnet_mha**: pspnet [mha], mIoU 0.9791

![pspnet_mha](../pets/pspnet_mha/vis_test.png)

**pspnet_rep_flick_conv3_s2**: pspnet [rep-flick-conv3-r8], mIoU 0.9791

![pspnet_rep_flick_conv3_s2](../pets/pspnet_rep_flick_conv3_s2/vis_test.png)

**deeplabv3plus**: deeplabv3plus [none], mIoU 0.9790

![deeplabv3plus](../pets/deeplabv3plus/vis_test.png)

**deeplabv3plus_rep_flick_static3**: deeplabv3plus [rep-flick-static3], mIoU 0.9789

![deeplabv3plus_rep_flick_static3](../pets/deeplabv3plus_rep_flick_static3/vis_test.png)

**pspnet_cla**: pspnet [cla], mIoU 0.9789

![pspnet_cla](../pets/pspnet_cla/vis_test.png)

**pspnet**: pspnet [none], mIoU 0.9789

![pspnet](../pets/pspnet/vis_test.png)

**pspnet_rep_mha_s1**: pspnet [rep-mha], mIoU 0.9788

![pspnet_rep_mha_s1](../pets/pspnet_rep_mha_s1/vis_test.png)

**deeplabv3plus_rep_flick_conv3**: deeplabv3plus [rep-flick-conv3-r8], mIoU 0.9788

![deeplabv3plus_rep_flick_conv3](../pets/deeplabv3plus_rep_flick_conv3/vis_test.png)

**pspnet_rep_mha**: pspnet [rep-mha], mIoU 0.9788

![pspnet_rep_mha](../pets/pspnet_rep_mha/vis_test.png)

**deeplabv3plus_rep_flick_linear**: deeplabv3plus [rep-flick-sector1], mIoU 0.9786

![deeplabv3plus_rep_flick_linear](../pets/deeplabv3plus_rep_flick_linear/vis_test.png)

**pspnet_rep_flick_regional2_s2**: pspnet [rep-flick-sector2], mIoU 0.9786

![pspnet_rep_flick_regional2_s2](../pets/pspnet_rep_flick_regional2_s2/vis_test.png)

**pspnet_rep_flick_linear_s2**: pspnet [rep-flick-sector1], mIoU 0.9785

![pspnet_rep_flick_linear_s2](../pets/pspnet_rep_flick_linear_s2/vis_test.png)

**pspnet_rep_flick_static3_s1**: pspnet [rep-flick-static3], mIoU 0.9785

![pspnet_rep_flick_static3_s1](../pets/pspnet_rep_flick_static3_s1/vis_test.png)

**deeplabv3plus_rep_mha**: deeplabv3plus [rep-mha], mIoU 0.9785

![deeplabv3plus_rep_mha](../pets/deeplabv3plus_rep_mha/vis_test.png)

**deeplabv3plus_cla**: deeplabv3plus [cla], mIoU 0.9785

![deeplabv3plus_cla](../pets/deeplabv3plus_cla/vis_test.png)

**pspnet_rep_cla**: pspnet [rep-cla], mIoU 0.9785

![pspnet_rep_cla](../pets/pspnet_rep_cla/vis_test.png)

**pspnet_rep_flick_conv3**: pspnet [rep-flick-conv3-r8], mIoU 0.9785

![pspnet_rep_flick_conv3](../pets/pspnet_rep_flick_conv3/vis_test.png)

**pspnet_rep_cla_s1**: pspnet [rep-cla], mIoU 0.9784

![pspnet_rep_cla_s1](../pets/pspnet_rep_cla_s1/vis_test.png)

**pspnet_s1**: pspnet [none], mIoU 0.9784

![pspnet_s1](../pets/pspnet_s1/vis_test.png)

**pspnet_rep_flick_static3_s2**: pspnet [rep-flick-static3], mIoU 0.9783

![pspnet_rep_flick_static3_s2](../pets/pspnet_rep_flick_static3_s2/vis_test.png)

**pspnet_rep_flick_linear_s1**: pspnet [rep-flick-sector1], mIoU 0.9783

![pspnet_rep_flick_linear_s1](../pets/pspnet_rep_flick_linear_s1/vis_test.png)

**pspnet_rep_flick_regional2_s1**: pspnet [rep-flick-sector2], mIoU 0.9783

![pspnet_rep_flick_regional2_s1](../pets/pspnet_rep_flick_regional2_s1/vis_test.png)

**pspnet_rep_flick_regional2**: pspnet [rep-flick-sector2], mIoU 0.9782

![pspnet_rep_flick_regional2](../pets/pspnet_rep_flick_regional2/vis_test.png)

**deeplabv3plus_rep_cla**: deeplabv3plus [rep-cla], mIoU 0.9781

![deeplabv3plus_rep_cla](../pets/deeplabv3plus_rep_cla/vis_test.png)

**pspnet_rep_flick_conv3_s1**: pspnet [rep-flick-conv3-r8], mIoU 0.9780

![pspnet_rep_flick_conv3_s1](../pets/pspnet_rep_flick_conv3_s1/vis_test.png)

**deeplabv3plus_rep_flick_regional2**: deeplabv3plus [rep-flick-sector2], mIoU 0.9780

![deeplabv3plus_rep_flick_regional2](../pets/deeplabv3plus_rep_flick_regional2/vis_test.png)

**pspnet_rep_flick_static3**: pspnet [rep-flick-static3], mIoU 0.9779

![pspnet_rep_flick_static3](../pets/pspnet_rep_flick_static3/vis_test.png)

**pspnet_rep_flick_linear**: pspnet [rep-flick-sector1], mIoU 0.9779

![pspnet_rep_flick_linear](../pets/pspnet_rep_flick_linear/vis_test.png)

**deeplabv3plus_rep_convnn**: deeplabv3plus [rep-convnn-k9-depthwise], mIoU 0.9778

![deeplabv3plus_rep_convnn](../pets/deeplabv3plus_rep_convnn/vis_test.png)

**deeplabv3plus_rep_none**: deeplabv3plus [rep-none], mIoU 0.9778

![deeplabv3plus_rep_none](../pets/deeplabv3plus_rep_none/vis_test.png)

**pspnet_rep_none**: pspnet [rep-none], mIoU 0.9776

![pspnet_rep_none](../pets/pspnet_rep_none/vis_test.png)

**deeplabv3plus_mha**: deeplabv3plus [mha], mIoU 0.9773

![deeplabv3plus_mha](../pets/deeplabv3plus_mha/vis_test.png)

**fcn8s**: fcn8s [none], mIoU 0.9771

![fcn8s](../pets/fcn8s/vis_test.png)

**segnet**: segnet [none], mIoU 0.9750

![segnet](../pets/segnet/vis_test.png)

**unet_mhla_lv3**: unet [mhla-lv3], mIoU 0.9537

![unet_mhla_lv3](../pets/unet_mhla_lv3/vis_test.png)

**unet_cla_lv3**: unet [cla-lv3], mIoU 0.9536

![unet_cla_lv3](../pets/unet_cla_lv3/vis_test.png)

**unet_mhla**: unet [mhla], mIoU 0.9525

![unet_mhla](../pets/unet_mhla/vis_test.png)

**unet_cla**: unet [cla], mIoU 0.9517

![unet_cla](../pets/unet_cla/vis_test.png)

**unet_mha_lv3**: unet [mha-lv3], mIoU 0.9510

![unet_mha_lv3](../pets/unet_mha_lv3/vis_test.png)

**unet_flick_linear**: unet [flick-sector1], mIoU 0.9509

![unet_flick_linear](../pets/unet_flick_linear/vis_test.png)

**unet_flick_conv3**: unet [flick-conv3-r8], mIoU 0.9507

![unet_flick_conv3](../pets/unet_flick_conv3/vis_test.png)

**unet_flick_regional2**: unet [flick-sector2], mIoU 0.9486

![unet_flick_regional2](../pets/unet_flick_regional2/vis_test.png)

**unet_flick_static3**: unet [flick-static3], mIoU 0.9480

![unet_flick_static3](../pets/unet_flick_static3/vis_test.png)

**segformer_b1_mhla_512**: segformer-b1 [mhla], mIoU 0.9474

![segformer_b1_mhla_512](../pets/segformer_b1_mhla_512/vis_test.png)

**unet_rep_cla_lv2_loc3**: unet [rep-cla-loc3-lv2], mIoU 0.9471

![unet_rep_cla_lv2_loc3](../pets/unet_rep_cla_lv2_loc3/vis_test.png)

**unet_rep_cla_lv1**: unet [rep-cla], mIoU 0.9459

![unet_rep_cla_lv1](../pets/unet_rep_cla_lv1/vis_test.png)

**segformer_b1_cla_512**: segformer-b1 [cla], mIoU 0.9458

![segformer_b1_cla_512](../pets/segformer_b1_cla_512/vis_test.png)

**unet_rep_mhla_lv1**: unet [rep-mhla], mIoU 0.9458

![unet_rep_mhla_lv1](../pets/unet_rep_mhla_lv1/vis_test.png)

**unet_rep_cla_lv2_blk2_loc3**: unet [rep-cla-blk2-loc3-lv2], mIoU 0.9452

![unet_rep_cla_lv2_blk2_loc3](../pets/unet_rep_cla_lv2_blk2_loc3/vis_test.png)

**unet_mha**: unet [mha], mIoU 0.9445

![unet_mha](../pets/unet_mha/vis_test.png)

**unet_rep_lv2_flick_static3**: unet [rep-flick-static3-lv2], mIoU 0.9435

![unet_rep_lv2_flick_static3](../pets/unet_rep_lv2_flick_static3/vis_test.png)

**unet_convnn_sampled**: unet [convnn-sampled-k9-depthwise-random64], mIoU 0.9432

![unet_convnn_sampled](../pets/unet_convnn_sampled/vis_test.png)

**segformer_b1_flick_static3_512**: segformer-b1 [flick-static3], mIoU 0.9430

![segformer_b1_flick_static3_512](../pets/segformer_b1_flick_static3_512/vis_test.png)

**unet**: unet [none], mIoU 0.9427

![unet](../pets/unet/vis_test.png)

**segformer_b2_cla_s1**: segformer-b2 [cla], mIoU 0.9423

![segformer_b2_cla_s1](../pets/segformer_b2_cla_s1/vis_test.png)

**unet_convnn_fast**: unet [convnn-fast-k9-depthwise], mIoU 0.9420

![unet_convnn_fast](../pets/unet_convnn_fast/vis_test.png)

**unet_convnn**: unet [convnn-k9-depthwise], mIoU 0.9420

![unet_convnn](../pets/unet_convnn/vis_test.png)

**segformer_b2_cla_s2**: segformer-b2 [cla], mIoU 0.9418

![segformer_b2_cla_s2](../pets/segformer_b2_cla_s2/vis_test.png)

**unet_kvt**: unet [kvt-top64], mIoU 0.9415

![unet_kvt](../pets/unet_kvt/vis_test.png)

**segformer_b2_cla**: segformer-b2 [cla], mIoU 0.9413

![segformer_b2_cla](../pets/segformer_b2_cla/vis_test.png)

**segformer_b2_mha_s2**: segformer-b2 [mha], mIoU 0.9412

![segformer_b2_mha_s2](../pets/segformer_b2_mha_s2/vis_test.png)

**unet_rep_lv2_flick_conv3**: unet [rep-flick-conv3-r8-lv2], mIoU 0.9406

![unet_rep_lv2_flick_conv3](../pets/unet_rep_lv2_flick_conv3/vis_test.png)

**segformer_b2_mhla**: segformer-b2 [mhla], mIoU 0.9406

![segformer_b2_mhla](../pets/segformer_b2_mhla/vis_test.png)

**segformer_b1_flick_conv3_512**: segformer-b1 [flick-conv3-r8], mIoU 0.9406

![segformer_b1_flick_conv3_512](../pets/segformer_b1_flick_conv3_512/vis_test.png)

**segformer_b2_mha_s1**: segformer-b2 [mha], mIoU 0.9399

![segformer_b2_mha_s1](../pets/segformer_b2_mha_s1/vis_test.png)

**segformer_b1_cla_kv2**: segformer-b1 [cla-kv2], mIoU 0.9384

![segformer_b1_cla_kv2](../pets/segformer_b1_cla_kv2/vis_test.png)

**segformer_b1_cla_softmax**: segformer-b1 [cla-softmax], mIoU 0.9382

![segformer_b1_cla_softmax](../pets/segformer_b1_cla_softmax/vis_test.png)

**segformer_b1_cla_loc3**: segformer-b1 [cla-loc3], mIoU 0.9381

![segformer_b1_cla_loc3](../pets/segformer_b1_cla_loc3/vis_test.png)

**segformer_b1_mhla**: segformer-b1 [mhla], mIoU 0.9380

![segformer_b1_mhla](../pets/segformer_b1_mhla/vis_test.png)

**segformer_b1_mha_512**: segformer-b1 [mha], mIoU 0.9373

![segformer_b1_mha_512](../pets/segformer_b1_mha_512/vis_test.png)

**segformer_b2_mha**: segformer-b2 [mha], mIoU 0.9367

![segformer_b2_mha](../pets/segformer_b2_mha/vis_test.png)

**unet_rep_kvt_lv2**: unet [rep-kvt-top64-lv2], mIoU 0.9360

![unet_rep_kvt_lv2](../pets/unet_rep_kvt_lv2/vis_test.png)

**segformer_b1_flick_regional2_512**: segformer-b1 [flick-sector2], mIoU 0.9359

![segformer_b1_flick_regional2_512](../pets/segformer_b1_flick_regional2_512/vis_test.png)

**segformer_b1_flick_linear_512**: segformer-b1 [flick-sector1], mIoU 0.9358

![segformer_b1_flick_linear_512](../pets/segformer_b1_flick_linear_512/vis_test.png)

**segformer_b1_cla_relu**: segformer-b1 [cla-relu], mIoU 0.9353

![segformer_b1_cla_relu](../pets/segformer_b1_cla_relu/vis_test.png)

**segformer_b2_flick_static3**: segformer-b2 [flick-static3], mIoU 0.9349

![segformer_b2_flick_static3](../pets/segformer_b2_flick_static3/vis_test.png)

**unet_rep_cla_lv2_d1**: unet [rep-cla-d1-lv2], mIoU 0.9348

![unet_rep_cla_lv2_d1](../pets/unet_rep_cla_lv2_d1/vis_test.png)

**segformer_b1_cla_blk2_loc3**: segformer-b1 [cla-blk2-loc3], mIoU 0.9346

![segformer_b1_cla_blk2_loc3](../pets/segformer_b1_cla_blk2_loc3/vis_test.png)

**segformer_b1_cla_convbackend**: segformer-b1 [cla-convbk], mIoU 0.9345

![segformer_b1_cla_convbackend](../pets/segformer_b1_cla_convbackend/vis_test.png)

**segformer_b1_mha**: segformer-b1 [mha], mIoU 0.9343

![segformer_b1_mha](../pets/segformer_b1_mha/vis_test.png)

**segformer_b1_cla**: segformer-b1 [cla], mIoU 0.9339

![segformer_b1_cla](../pets/segformer_b1_cla/vis_test.png)

**segformer_b2_flick_linear_s1**: segformer-b2 [flick-sector1], mIoU 0.9335

![segformer_b2_flick_linear_s1](../pets/segformer_b2_flick_linear_s1/vis_test.png)

**segformer_b2_flick_conv3_s2**: segformer-b2 [flick-conv3-r8], mIoU 0.9334

![segformer_b2_flick_conv3_s2](../pets/segformer_b2_flick_conv3_s2/vis_test.png)

**unet_rep_mha_lv1**: unet [rep-mha], mIoU 0.9332

![unet_rep_mha_lv1](../pets/unet_rep_mha_lv1/vis_test.png)

**unet_rep_kvt_lv1**: unet [rep-kvt-top64], mIoU 0.9331

![unet_rep_kvt_lv1](../pets/unet_rep_kvt_lv1/vis_test.png)

**unet_rep_mha_lv2**: unet [rep-mha-lv2], mIoU 0.9324

![unet_rep_mha_lv2](../pets/unet_rep_mha_lv2/vis_test.png)

**segformer_b1_cla_blk2**: segformer-b1 [cla-blk2], mIoU 0.9323

![segformer_b1_cla_blk2](../pets/segformer_b1_cla_blk2/vis_test.png)

**unet_rep_cla_lv2**: unet [rep-cla-lv2], mIoU 0.9318

![unet_rep_cla_lv2](../pets/unet_rep_cla_lv2/vis_test.png)

**segformer_b2_flick_static3_s2**: segformer-b2 [flick-static3], mIoU 0.9316

![segformer_b2_flick_static3_s2](../pets/segformer_b2_flick_static3_s2/vis_test.png)

**segformer_b2_flick_static3_s1**: segformer-b2 [flick-static3], mIoU 0.9316

![segformer_b2_flick_static3_s1](../pets/segformer_b2_flick_static3_s1/vis_test.png)

**unet_rep_cla_lv2_softmax**: unet [rep-cla-softmax-lv2], mIoU 0.9315

![unet_rep_cla_lv2_softmax](../pets/unet_rep_cla_lv2_softmax/vis_test.png)

**segformer_b1_cla_focused**: segformer-b1 [cla-focused], mIoU 0.9315

![segformer_b1_cla_focused](../pets/segformer_b1_cla_focused/vis_test.png)

**unet_rep_none_lv1**: unet [rep-none], mIoU 0.9315

![unet_rep_none_lv1](../pets/unet_rep_none_lv1/vis_test.png)

**segformer_b2_flick_linear**: segformer-b2 [flick-sector1], mIoU 0.9312

![segformer_b2_flick_linear](../pets/segformer_b2_flick_linear/vis_test.png)

**segformer_b1_cla_blk4**: segformer-b1 [cla-blk4], mIoU 0.9309

![segformer_b1_cla_blk4](../pets/segformer_b1_cla_blk4/vis_test.png)

**segformer_b2_flick_conv3_s1**: segformer-b2 [flick-conv3-r8], mIoU 0.9306

![segformer_b2_flick_conv3_s1](../pets/segformer_b2_flick_conv3_s1/vis_test.png)

**segformer_b1_flick_static3**: segformer-b1 [flick-static3], mIoU 0.9305

![segformer_b1_flick_static3](../pets/segformer_b1_flick_static3/vis_test.png)

**segformer_b2_flick_conv3**: segformer-b2 [flick-conv3-r8], mIoU 0.9305

![segformer_b2_flick_conv3](../pets/segformer_b2_flick_conv3/vis_test.png)

**unet_rep_cla_lv2_hd32**: unet [rep-cla-hd32-lv2], mIoU 0.9298

![unet_rep_cla_lv2_hd32](../pets/unet_rep_cla_lv2_hd32/vis_test.png)

**segformer_b2_flick_linear_s2**: segformer-b2 [flick-sector1], mIoU 0.9297

![segformer_b2_flick_linear_s2](../pets/segformer_b2_flick_linear_s2/vis_test.png)

**unet_rep_cla_lv2_relu**: unet [rep-cla-relu-lv2], mIoU 0.9292

![unet_rep_cla_lv2_relu](../pets/unet_rep_cla_lv2_relu/vis_test.png)

**unet_rep_mhla_lv2**: unet [rep-mhla-lv2], mIoU 0.9290

![unet_rep_mhla_lv2](../pets/unet_rep_mhla_lv2/vis_test.png)

**unet_rep_lv2_flick_regional2**: unet [rep-flick-sector2-lv2], mIoU 0.9282

![unet_rep_lv2_flick_regional2](../pets/unet_rep_lv2_flick_regional2/vis_test.png)

**unet_rep_cla_lv2_blk2**: unet [rep-cla-blk2-lv2], mIoU 0.9279

![unet_rep_cla_lv2_blk2](../pets/unet_rep_cla_lv2_blk2/vis_test.png)

**unet_rep_convnn_sampled_lv1**: unet [rep-convnn-sampled-k9-depthwise-random64], mIoU 0.9277

![unet_rep_convnn_sampled_lv1](../pets/unet_rep_convnn_sampled_lv1/vis_test.png)

**unet_rep_lv2_flick_linear**: unet [rep-flick-sector1-lv2], mIoU 0.9275

![unet_rep_lv2_flick_linear](../pets/unet_rep_lv2_flick_linear/vis_test.png)

**segformer_b2_flick_regional2_s1**: segformer-b2 [flick-sector2], mIoU 0.9268

![segformer_b2_flick_regional2_s1](../pets/segformer_b2_flick_regional2_s1/vis_test.png)

**unet_512**: unet [none], mIoU 0.9248

![unet_512](../pets/unet_512/vis_test.png)

**segformer_b0_mha**: segformer-b0 [mha], mIoU 0.9246

![segformer_b0_mha](../pets/segformer_b0_mha/vis_test.png)

**segformer_b2_flick_regional2**: segformer-b2 [flick-sector2], mIoU 0.9238

![segformer_b2_flick_regional2](../pets/segformer_b2_flick_regional2/vis_test.png)

**segformer_b0_kvt**: segformer-b0 [kvt-top64], mIoU 0.9236

![segformer_b0_kvt](../pets/segformer_b0_kvt/vis_test.png)

**segformer_b1_flick_conv3**: segformer-b1 [flick-conv3-r8], mIoU 0.9235

![segformer_b1_flick_conv3](../pets/segformer_b1_flick_conv3/vis_test.png)

**segformer_b1_flick_linear**: segformer-b1 [flick-sector1], mIoU 0.9235

![segformer_b1_flick_linear](../pets/segformer_b1_flick_linear/vis_test.png)

**unet_rep_mha_lv3**: unet [rep-mha-lv3], mIoU 0.9225

![unet_rep_mha_lv3](../pets/unet_rep_mha_lv3/vis_test.png)

**segformer_b1_flick_regional2**: segformer-b1 [flick-sector2], mIoU 0.9216

![segformer_b1_flick_regional2](../pets/segformer_b1_flick_regional2/vis_test.png)

**segformer_b0_convnn**: segformer-b0 [convnn-k9-depthwise], mIoU 0.9213

![segformer_b0_convnn](../pets/segformer_b0_convnn/vis_test.png)

**segformer_b2_flick_regional2_s2**: segformer-b2 [flick-sector2], mIoU 0.9206

![segformer_b2_flick_regional2_s2](../pets/segformer_b2_flick_regional2_s2/vis_test.png)

**segformer_b0_cla**: segformer-b0 [cla], mIoU 0.9205

![segformer_b0_cla](../pets/segformer_b0_cla/vis_test.png)

**segformer_b0_mhla**: segformer-b0 [mhla], mIoU 0.9179

![segformer_b0_mhla](../pets/segformer_b0_mhla/vis_test.png)

**unet_rep_cla_lv3**: unet [rep-cla-lv3], mIoU 0.9175

![unet_rep_cla_lv3](../pets/unet_rep_cla_lv3/vis_test.png)

**unet_rep_convnn_lv1**: unet [rep-convnn-k9-depthwise], mIoU 0.9155

![unet_rep_convnn_lv1](../pets/unet_rep_convnn_lv1/vis_test.png)

**unet_rep_mhla_lv3**: unet [rep-mhla-lv3], mIoU 0.9147

![unet_rep_mhla_lv3](../pets/unet_rep_mhla_lv3/vis_test.png)

**unet_rep_convnn_lv2**: unet [rep-convnn-k9-depthwise-lv2], mIoU 0.9095

![unet_rep_convnn_lv2](../pets/unet_rep_convnn_lv2/vis_test.png)

**unet_rep_mha_lv3_512**: unet [rep-mha-lv3], mIoU 0.9075

![unet_rep_mha_lv3_512](../pets/unet_rep_mha_lv3_512/vis_test.png)

**unet_rep_none_lv2**: unet [rep-none-lv2], mIoU 0.8943

![unet_rep_none_lv2](../pets/unet_rep_none_lv2/vis_test.png)

**unet_rep_cla_lv3_512**: unet [rep-cla-lv3], mIoU 0.8827

![unet_rep_cla_lv3_512](../pets/unet_rep_cla_lv3_512/vis_test.png)

**unet_rep_mhla_lv5**: unet [rep-mhla-lv5], mIoU 0.8339

![unet_rep_mhla_lv5](../pets/unet_rep_mhla_lv5/vis_test.png)

**unet_rep_none_lv3**: unet [rep-none-lv3], mIoU 0.8313

![unet_rep_none_lv3](../pets/unet_rep_none_lv3/vis_test.png)

**unet_rep_cla_lv5**: unet [rep-cla-lv5], mIoU 0.8210

![unet_rep_cla_lv5](../pets/unet_rep_cla_lv5/vis_test.png)

**unet_rep_cla_lv5_512**: unet [rep-cla-lv5], mIoU 0.7152

![unet_rep_cla_lv5_512](../pets/unet_rep_cla_lv5_512/vis_test.png)

**unet_rep_none_lv5**: unet [rep-none-lv5], mIoU 0.6725

![unet_rep_none_lv5](../pets/unet_rep_none_lv5/vis_test.png)

### Pascal VOC 2012 (val)

**pspnet_rep_mha_s1**: pspnet [rep-mha], mIoU 0.7609

![pspnet_rep_mha_s1](../voc/pspnet_rep_mha_s1/vis_test.png)

**deeplabv3plus_cla**: deeplabv3plus [cla], mIoU 0.7608

![deeplabv3plus_cla](../voc/deeplabv3plus_cla/vis_test.png)

**deeplabv3plus**: deeplabv3plus [none], mIoU 0.7588

![deeplabv3plus](../voc/deeplabv3plus/vis_test.png)

**deeplabv3plus_rep_cla**: deeplabv3plus [rep-cla], mIoU 0.7568

![deeplabv3plus_rep_cla](../voc/deeplabv3plus_rep_cla/vis_test.png)

**deeplabv3plus_mha**: deeplabv3plus [mha], mIoU 0.7565

![deeplabv3plus_mha](../voc/deeplabv3plus_mha/vis_test.png)

**pspnet_rep_cla**: pspnet [rep-cla], mIoU 0.7556

![pspnet_rep_cla](../voc/pspnet_rep_cla/vis_test.png)

**deeplabv3plus_rep_flick_linear**: deeplabv3plus [rep-flick-sector1], mIoU 0.7550

![deeplabv3plus_rep_flick_linear](../voc/deeplabv3plus_rep_flick_linear/vis_test.png)

**pspnet_rep_flick_linear**: pspnet [rep-flick-sector1], mIoU 0.7528

![pspnet_rep_flick_linear](../voc/pspnet_rep_flick_linear/vis_test.png)

**deeplabv3plus_rep_mha**: deeplabv3plus [rep-mha], mIoU 0.7526

![deeplabv3plus_rep_mha](../voc/deeplabv3plus_rep_mha/vis_test.png)

**deeplabv3plus_rep_convnn**: deeplabv3plus [rep-convnn-k9-depthwise], mIoU 0.7524

![deeplabv3plus_rep_convnn](../voc/deeplabv3plus_rep_convnn/vis_test.png)

**pspnet_rep_flick_linear_s1**: pspnet [rep-flick-sector1], mIoU 0.7522

![pspnet_rep_flick_linear_s1](../voc/pspnet_rep_flick_linear_s1/vis_test.png)

**pspnet_rep_mha**: pspnet [rep-mha], mIoU 0.7511

![pspnet_rep_mha](../voc/pspnet_rep_mha/vis_test.png)

**pspnet_mha**: pspnet [mha], mIoU 0.7500

![pspnet_mha](../voc/pspnet_mha/vis_test.png)

**pspnet_cla**: pspnet [cla], mIoU 0.7497

![pspnet_cla](../voc/pspnet_cla/vis_test.png)

**pspnet_rep_cla_s2**: pspnet [rep-cla], mIoU 0.7495

![pspnet_rep_cla_s2](../voc/pspnet_rep_cla_s2/vis_test.png)

**pspnet_rep_cla_s1**: pspnet [rep-cla], mIoU 0.7483

![pspnet_rep_cla_s1](../voc/pspnet_rep_cla_s1/vis_test.png)

**pspnet_s1**: pspnet [none], mIoU 0.7479

![pspnet_s1](../voc/pspnet_s1/vis_test.png)

**pspnet_rep_flick_linear_s2**: pspnet [rep-flick-sector1], mIoU 0.7479

![pspnet_rep_flick_linear_s2](../voc/pspnet_rep_flick_linear_s2/vis_test.png)

**deeplabv3plus_rep_flick_conv3**: deeplabv3plus [rep-flick-conv3-r8], mIoU 0.7477

![deeplabv3plus_rep_flick_conv3](../voc/deeplabv3plus_rep_flick_conv3/vis_test.png)

**pspnet_rep_mha_s2**: pspnet [rep-mha], mIoU 0.7469

![pspnet_rep_mha_s2](../voc/pspnet_rep_mha_s2/vis_test.png)

**pspnet_s2**: pspnet [none], mIoU 0.7468

![pspnet_s2](../voc/pspnet_s2/vis_test.png)

**pspnet_rep_flick_conv3_s1**: pspnet [rep-flick-conv3-r8], mIoU 0.7461

![pspnet_rep_flick_conv3_s1](../voc/pspnet_rep_flick_conv3_s1/vis_test.png)

**deeplabv3plus_rep_flick_regional2**: deeplabv3plus [rep-flick-sector2], mIoU 0.7459

![deeplabv3plus_rep_flick_regional2](../voc/deeplabv3plus_rep_flick_regional2/vis_test.png)

**pspnet_rep_flick_conv3**: pspnet [rep-flick-conv3-r8], mIoU 0.7453

![pspnet_rep_flick_conv3](../voc/pspnet_rep_flick_conv3/vis_test.png)

**pspnet_rep_flick_regional2_s2**: pspnet [rep-flick-sector2], mIoU 0.7447

![pspnet_rep_flick_regional2_s2](../voc/pspnet_rep_flick_regional2_s2/vis_test.png)

**pspnet_rep_flick_conv3_s2**: pspnet [rep-flick-conv3-r8], mIoU 0.7420

![pspnet_rep_flick_conv3_s2](../voc/pspnet_rep_flick_conv3_s2/vis_test.png)

**pspnet_rep_flick_regional2_s1**: pspnet [rep-flick-sector2], mIoU 0.7400

![pspnet_rep_flick_regional2_s1](../voc/pspnet_rep_flick_regional2_s1/vis_test.png)

**pspnet**: pspnet [none], mIoU 0.7346

![pspnet](../voc/pspnet/vis_test.png)

**pspnet_rep_flick_regional2**: pspnet [rep-flick-sector2], mIoU 0.7333

![pspnet_rep_flick_regional2](../voc/pspnet_rep_flick_regional2/vis_test.png)

**deeplabv3plus_rep_flick_static3**: deeplabv3plus [rep-flick-static3], mIoU 0.7315

![deeplabv3plus_rep_flick_static3](../voc/deeplabv3plus_rep_flick_static3/vis_test.png)

**pspnet_rep_flick_static3**: pspnet [rep-flick-static3], mIoU 0.7072

![pspnet_rep_flick_static3](../voc/pspnet_rep_flick_static3/vis_test.png)

**pspnet_rep_flick_static3_s1**: pspnet [rep-flick-static3], mIoU 0.7066

![pspnet_rep_flick_static3_s1](../voc/pspnet_rep_flick_static3_s1/vis_test.png)

**fcn8s**: fcn8s [none], mIoU 0.7042

![fcn8s](../voc/fcn8s/vis_test.png)

**pspnet_rep_flick_static3_s2**: pspnet [rep-flick-static3], mIoU 0.7008

![pspnet_rep_flick_static3_s2](../voc/pspnet_rep_flick_static3_s2/vis_test.png)

**deeplabv3plus_rep_none**: deeplabv3plus [rep-none], mIoU 0.6924

![deeplabv3plus_rep_none](../voc/deeplabv3plus_rep_none/vis_test.png)

**pspnet_rep_none**: pspnet [rep-none], mIoU 0.6763

![pspnet_rep_none](../voc/pspnet_rep_none/vis_test.png)

**segnet**: segnet [none], mIoU 0.6279

![segnet](../voc/segnet/vis_test.png)

**segformer_b2_flick_static3_s2**: segformer-b2 [flick-static3], mIoU 0.2871

![segformer_b2_flick_static3_s2](../voc/segformer_b2_flick_static3_s2/vis_test.png)

**segformer_b1_flick_static3_512**: segformer-b1 [flick-static3], mIoU 0.2767

![segformer_b1_flick_static3_512](../voc/segformer_b1_flick_static3_512/vis_test.png)

**segformer_b1_cla_512**: segformer-b1 [cla], mIoU 0.2697

![segformer_b1_cla_512](../voc/segformer_b1_cla_512/vis_test.png)

**segformer_b2_flick_static3_s1**: segformer-b2 [flick-static3], mIoU 0.2690

![segformer_b2_flick_static3_s1](../voc/segformer_b2_flick_static3_s1/vis_test.png)

**segformer_b2_cla_s2**: segformer-b2 [cla], mIoU 0.2675

![segformer_b2_cla_s2](../voc/segformer_b2_cla_s2/vis_test.png)

**segformer_b1_mhla_512**: segformer-b1 [mhla], mIoU 0.2665

![segformer_b1_mhla_512](../voc/segformer_b1_mhla_512/vis_test.png)

**segformer_b2_flick_static3**: segformer-b2 [flick-static3], mIoU 0.2634

![segformer_b2_flick_static3](../voc/segformer_b2_flick_static3/vis_test.png)

**segformer_b2_cla**: segformer-b2 [cla], mIoU 0.2590

![segformer_b2_cla](../voc/segformer_b2_cla/vis_test.png)

**segformer_b1_flick_static3**: segformer-b1 [flick-static3], mIoU 0.2589

![segformer_b1_flick_static3](../voc/segformer_b1_flick_static3/vis_test.png)

**segformer_b1_cla_loc3**: segformer-b1 [cla-loc3], mIoU 0.2586

![segformer_b1_cla_loc3](../voc/segformer_b1_cla_loc3/vis_test.png)

**segformer_b2_mha_s2**: segformer-b2 [mha], mIoU 0.2556

![segformer_b2_mha_s2](../voc/segformer_b2_mha_s2/vis_test.png)

**segformer_b2_cla_s1**: segformer-b2 [cla], mIoU 0.2555

![segformer_b2_cla_s1](../voc/segformer_b2_cla_s1/vis_test.png)

**segformer_b2_mhla**: segformer-b2 [mhla], mIoU 0.2545

![segformer_b2_mhla](../voc/segformer_b2_mhla/vis_test.png)

**segformer_b1_cla_blk2_loc3**: segformer-b1 [cla-blk2-loc3], mIoU 0.2529

![segformer_b1_cla_blk2_loc3](../voc/segformer_b1_cla_blk2_loc3/vis_test.png)

**segformer_b2_mha_s1**: segformer-b2 [mha], mIoU 0.2499

![segformer_b2_mha_s1](../voc/segformer_b2_mha_s1/vis_test.png)

**segformer_b1_cla**: segformer-b1 [cla], mIoU 0.2487

![segformer_b1_cla](../voc/segformer_b1_cla/vis_test.png)

**segformer_b1_cla_softmax**: segformer-b1 [cla-softmax], mIoU 0.2468

![segformer_b1_cla_softmax](../voc/segformer_b1_cla_softmax/vis_test.png)

**segformer_b2_mha**: segformer-b2 [mha], mIoU 0.2436

![segformer_b2_mha](../voc/segformer_b2_mha/vis_test.png)

**segformer_b1_flick_conv3_512**: segformer-b1 [flick-conv3-r8], mIoU 0.2419

![segformer_b1_flick_conv3_512](../voc/segformer_b1_flick_conv3_512/vis_test.png)

**segformer_b1_cla_relu**: segformer-b1 [cla-relu], mIoU 0.2414

![segformer_b1_cla_relu](../voc/segformer_b1_cla_relu/vis_test.png)

**segformer_b1_mha_512**: segformer-b1 [mha], mIoU 0.2407

![segformer_b1_mha_512](../voc/segformer_b1_mha_512/vis_test.png)

**segformer_b1_cla_convbackend**: segformer-b1 [cla-convbk], mIoU 0.2403

![segformer_b1_cla_convbackend](../voc/segformer_b1_cla_convbackend/vis_test.png)

**segformer_b1_mha**: segformer-b1 [mha], mIoU 0.2401

![segformer_b1_mha](../voc/segformer_b1_mha/vis_test.png)

**segformer_b1_cla_blk2**: segformer-b1 [cla-blk2], mIoU 0.2338

![segformer_b1_cla_blk2](../voc/segformer_b1_cla_blk2/vis_test.png)

**segformer_b1_cla_blk4**: segformer-b1 [cla-blk4], mIoU 0.2306

![segformer_b1_cla_blk4](../voc/segformer_b1_cla_blk4/vis_test.png)

**segformer_b1_cla_kv2**: segformer-b1 [cla-kv2], mIoU 0.2300

![segformer_b1_cla_kv2](../voc/segformer_b1_cla_kv2/vis_test.png)

**segformer_b1_mhla**: segformer-b1 [mhla], mIoU 0.2299

![segformer_b1_mhla](../voc/segformer_b1_mhla/vis_test.png)

**segformer_b1_cla_focused**: segformer-b1 [cla-focused], mIoU 0.2296

![segformer_b1_cla_focused](../voc/segformer_b1_cla_focused/vis_test.png)

**segformer_b2_flick_regional2**: segformer-b2 [flick-sector2], mIoU 0.2294

![segformer_b2_flick_regional2](../voc/segformer_b2_flick_regional2/vis_test.png)

**segformer_b2_flick_linear_s1**: segformer-b2 [flick-sector1], mIoU 0.2274

![segformer_b2_flick_linear_s1](../voc/segformer_b2_flick_linear_s1/vis_test.png)

**segformer_b0_mhla**: segformer-b0 [mhla], mIoU 0.2202

![segformer_b0_mhla](../voc/segformer_b0_mhla/vis_test.png)

**segformer_b2_flick_regional2_s1**: segformer-b2 [flick-sector2], mIoU 0.2163

![segformer_b2_flick_regional2_s1](../voc/segformer_b2_flick_regional2_s1/vis_test.png)

**segformer_b0_cla**: segformer-b0 [cla], mIoU 0.2150

![segformer_b0_cla](../voc/segformer_b0_cla/vis_test.png)

**segformer_b2_flick_linear**: segformer-b2 [flick-sector1], mIoU 0.2144

![segformer_b2_flick_linear](../voc/segformer_b2_flick_linear/vis_test.png)

**segformer_b2_flick_conv3_s1**: segformer-b2 [flick-conv3-r8], mIoU 0.2130

![segformer_b2_flick_conv3_s1](../voc/segformer_b2_flick_conv3_s1/vis_test.png)

**segformer_b0_mha**: segformer-b0 [mha], mIoU 0.2117

![segformer_b0_mha](../voc/segformer_b0_mha/vis_test.png)

**segformer_b1_flick_linear_512**: segformer-b1 [flick-sector1], mIoU 0.2107

![segformer_b1_flick_linear_512](../voc/segformer_b1_flick_linear_512/vis_test.png)

**segformer_b2_flick_linear_s2**: segformer-b2 [flick-sector1], mIoU 0.2106

![segformer_b2_flick_linear_s2](../voc/segformer_b2_flick_linear_s2/vis_test.png)

**segformer_b0_convnn**: segformer-b0 [convnn-k9-depthwise], mIoU 0.2102

![segformer_b0_convnn](../voc/segformer_b0_convnn/vis_test.png)

**segformer_b2_flick_conv3**: segformer-b2 [flick-conv3-r8], mIoU 0.2098

![segformer_b2_flick_conv3](../voc/segformer_b2_flick_conv3/vis_test.png)

**segformer_b1_flick_regional2_512**: segformer-b1 [flick-sector2], mIoU 0.2085

![segformer_b1_flick_regional2_512](../voc/segformer_b1_flick_regional2_512/vis_test.png)

**segformer_b1_flick_conv3**: segformer-b1 [flick-conv3-r8], mIoU 0.2047

![segformer_b1_flick_conv3](../voc/segformer_b1_flick_conv3/vis_test.png)

**segformer_b0_kvt**: segformer-b0 [kvt-top64], mIoU 0.2036

![segformer_b0_kvt](../voc/segformer_b0_kvt/vis_test.png)

**segformer_b2_flick_conv3_s2**: segformer-b2 [flick-conv3-r8], mIoU 0.2011

![segformer_b2_flick_conv3_s2](../voc/segformer_b2_flick_conv3_s2/vis_test.png)

**unet_mhla_lv3**: unet [mhla-lv3], mIoU 0.1966

![unet_mhla_lv3](../voc/unet_mhla_lv3/vis_test.png)

**segformer_b1_flick_regional2**: segformer-b1 [flick-sector2], mIoU 0.1961

![segformer_b1_flick_regional2](../voc/segformer_b1_flick_regional2/vis_test.png)

**unet_cla_lv3**: unet [cla-lv3], mIoU 0.1944

![unet_cla_lv3](../voc/unet_cla_lv3/vis_test.png)

**segformer_b1_flick_linear**: segformer-b1 [flick-sector1], mIoU 0.1940

![segformer_b1_flick_linear](../voc/segformer_b1_flick_linear/vis_test.png)

**unet_mhla**: unet [mhla], mIoU 0.1934

![unet_mhla](../voc/unet_mhla/vis_test.png)

**unet_rep_lv2_flick_conv3**: unet [rep-flick-conv3-r8-lv2], mIoU 0.1877

![unet_rep_lv2_flick_conv3](../voc/unet_rep_lv2_flick_conv3/vis_test.png)

**segformer_b2_flick_regional2_s2**: segformer-b2 [flick-sector2], mIoU 0.1815

![segformer_b2_flick_regional2_s2](../voc/segformer_b2_flick_regional2_s2/vis_test.png)

**unet_rep_cla_lv3**: unet [rep-cla-lv3], mIoU 0.1775

![unet_rep_cla_lv3](../voc/unet_rep_cla_lv3/vis_test.png)

**unet_mha_lv3**: unet [mha-lv3], mIoU 0.1764

![unet_mha_lv3](../voc/unet_mha_lv3/vis_test.png)

**unet_rep_cla_lv1**: unet [rep-cla], mIoU 0.1746

![unet_rep_cla_lv1](../voc/unet_rep_cla_lv1/vis_test.png)

**unet_rep_mhla_lv3**: unet [rep-mhla-lv3], mIoU 0.1735

![unet_rep_mhla_lv3](../voc/unet_rep_mhla_lv3/vis_test.png)

**unet_rep_cla_lv2**: unet [rep-cla-lv2], mIoU 0.1701

![unet_rep_cla_lv2](../voc/unet_rep_cla_lv2/vis_test.png)

**unet_rep_cla_lv2_loc3**: unet [rep-cla-loc3-lv2], mIoU 0.1663

![unet_rep_cla_lv2_loc3](../voc/unet_rep_cla_lv2_loc3/vis_test.png)

**unet_rep_cla_lv2_d1**: unet [rep-cla-d1-lv2], mIoU 0.1652

![unet_rep_cla_lv2_d1](../voc/unet_rep_cla_lv2_d1/vis_test.png)

**unet_flick_linear**: unet [flick-sector1], mIoU 0.1624

![unet_flick_linear](../voc/unet_flick_linear/vis_test.png)

**unet_rep_none_lv1**: unet [rep-none], mIoU 0.1612

![unet_rep_none_lv1](../voc/unet_rep_none_lv1/vis_test.png)

**unet_flick_static3**: unet [flick-static3], mIoU 0.1586

![unet_flick_static3](../voc/unet_flick_static3/vis_test.png)

**unet_flick_regional2**: unet [flick-sector2], mIoU 0.1568

![unet_flick_regional2](../voc/unet_flick_regional2/vis_test.png)

**unet**: unet [none], mIoU 0.1554

![unet](../voc/unet/vis_test.png)

**unet_rep_mha_lv3**: unet [rep-mha-lv3], mIoU 0.1543

![unet_rep_mha_lv3](../voc/unet_rep_mha_lv3/vis_test.png)

**unet_rep_cla_lv2_hd32**: unet [rep-cla-hd32-lv2], mIoU 0.1536

![unet_rep_cla_lv2_hd32](../voc/unet_rep_cla_lv2_hd32/vis_test.png)

**unet_flick_conv3**: unet [flick-conv3-r8], mIoU 0.1528

![unet_flick_conv3](../voc/unet_flick_conv3/vis_test.png)

**unet_cla**: unet [cla], mIoU 0.1487

![unet_cla](../voc/unet_cla/vis_test.png)

**unet_rep_mhla_lv1**: unet [rep-mhla], mIoU 0.1459

![unet_rep_mhla_lv1](../voc/unet_rep_mhla_lv1/vis_test.png)

**unet_rep_cla_lv2_relu**: unet [rep-cla-relu-lv2], mIoU 0.1428

![unet_rep_cla_lv2_relu](../voc/unet_rep_cla_lv2_relu/vis_test.png)

**unet_rep_cla_lv2_softmax**: unet [rep-cla-softmax-lv2], mIoU 0.1420

![unet_rep_cla_lv2_softmax](../voc/unet_rep_cla_lv2_softmax/vis_test.png)

**unet_rep_lv2_flick_regional2**: unet [rep-flick-sector2-lv2], mIoU 0.1370

![unet_rep_lv2_flick_regional2](../voc/unet_rep_lv2_flick_regional2/vis_test.png)

**unet_rep_lv2_flick_linear**: unet [rep-flick-sector1-lv2], mIoU 0.1338

![unet_rep_lv2_flick_linear](../voc/unet_rep_lv2_flick_linear/vis_test.png)

**unet_rep_none_lv2**: unet [rep-none-lv2], mIoU 0.1336

![unet_rep_none_lv2](../voc/unet_rep_none_lv2/vis_test.png)

**unet_rep_lv2_flick_static3**: unet [rep-flick-static3-lv2], mIoU 0.1325

![unet_rep_lv2_flick_static3](../voc/unet_rep_lv2_flick_static3/vis_test.png)

**unet_rep_cla_lv2_blk2_loc3**: unet [rep-cla-blk2-loc3-lv2], mIoU 0.1295

![unet_rep_cla_lv2_blk2_loc3](../voc/unet_rep_cla_lv2_blk2_loc3/vis_test.png)

**unet_rep_cla_lv3_512**: unet [rep-cla-lv3], mIoU 0.1291

![unet_rep_cla_lv3_512](../voc/unet_rep_cla_lv3_512/vis_test.png)

**unet_convnn_fast**: unet [convnn-fast-k9-depthwise], mIoU 0.1285

![unet_convnn_fast](../voc/unet_convnn_fast/vis_test.png)

**unet_rep_cla_lv2_blk2**: unet [rep-cla-blk2-lv2], mIoU 0.1285

![unet_rep_cla_lv2_blk2](../voc/unet_rep_cla_lv2_blk2/vis_test.png)

**unet_convnn_sampled**: unet [convnn-sampled-k9-depthwise-random64], mIoU 0.1276

![unet_convnn_sampled](../voc/unet_convnn_sampled/vis_test.png)

**unet_mha**: unet [mha], mIoU 0.1250

![unet_mha](../voc/unet_mha/vis_test.png)

**unet_rep_mhla_lv2**: unet [rep-mhla-lv2], mIoU 0.1243

![unet_rep_mhla_lv2](../voc/unet_rep_mhla_lv2/vis_test.png)

**unet_convnn**: unet [convnn-k9-depthwise], mIoU 0.1241

![unet_convnn](../voc/unet_convnn/vis_test.png)

**unet_rep_kvt_lv2**: unet [rep-kvt-top64-lv2], mIoU 0.1227

![unet_rep_kvt_lv2](../voc/unet_rep_kvt_lv2/vis_test.png)

**unet_rep_mha_lv1**: unet [rep-mha], mIoU 0.1174

![unet_rep_mha_lv1](../voc/unet_rep_mha_lv1/vis_test.png)

**unet_kvt**: unet [kvt-top64], mIoU 0.1173

![unet_kvt](../voc/unet_kvt/vis_test.png)

**unet_512**: unet [none], mIoU 0.1136

![unet_512](../voc/unet_512/vis_test.png)

**unet_rep_mha_lv2**: unet [rep-mha-lv2], mIoU 0.1042

![unet_rep_mha_lv2](../voc/unet_rep_mha_lv2/vis_test.png)

**unet_rep_convnn_lv2**: unet [rep-convnn-k9-depthwise-lv2], mIoU 0.1009

![unet_rep_convnn_lv2](../voc/unet_rep_convnn_lv2/vis_test.png)

**unet_rep_convnn_lv1**: unet [rep-convnn-k9-depthwise], mIoU 0.1009

![unet_rep_convnn_lv1](../voc/unet_rep_convnn_lv1/vis_test.png)

**unet_rep_mhla_lv5**: unet [rep-mhla-lv5], mIoU 0.0959

![unet_rep_mhla_lv5](../voc/unet_rep_mhla_lv5/vis_test.png)

**unet_rep_kvt_lv1**: unet [rep-kvt-top64], mIoU 0.0953

![unet_rep_kvt_lv1](../voc/unet_rep_kvt_lv1/vis_test.png)

**unet_rep_cla_lv5**: unet [rep-cla-lv5], mIoU 0.0927

![unet_rep_cla_lv5](../voc/unet_rep_cla_lv5/vis_test.png)

**unet_rep_convnn_sampled_lv1**: unet [rep-convnn-sampled-k9-depthwise-random64], mIoU 0.0892

![unet_rep_convnn_sampled_lv1](../voc/unet_rep_convnn_sampled_lv1/vis_test.png)

**unet_rep_mha_lv3_512**: unet [rep-mha-lv3], mIoU 0.0881

![unet_rep_mha_lv3_512](../voc/unet_rep_mha_lv3_512/vis_test.png)

**unet_rep_cla_lv5_512**: unet [rep-cla-lv5], mIoU 0.0878

![unet_rep_cla_lv5_512](../voc/unet_rep_cla_lv5_512/vis_test.png)

**unet_rep_none_lv3**: unet [rep-none-lv3], mIoU 0.0756

![unet_rep_none_lv3](../voc/unet_rep_none_lv3/vis_test.png)

**unet_rep_none_lv5**: unet [rep-none-lv5], mIoU 0.0388

![unet_rep_none_lv5](../voc/unet_rep_none_lv5/vis_test.png)
