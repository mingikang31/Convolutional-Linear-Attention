# Segmentation experiments

Test split at each image's original resolution (VOC: val). fg IoU: foreground IoU (CUB, Pets). ms/img: inference, batch 1. train h: training time without validation. peak GiB: training memory.

## 01_baselines: Classic models without attention, and SegFormer-B1

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9259 | 0.8717 | 0.9824 | 0.9205 | 0.9205 (50) | 31.0 | 3.9 | 0.35 | 4.4 |
| fcn8s | fcn8s | none | 0.9427 | 0.9006 | 0.9866 | 0.9435 | 0.9435 (50) | 33.0 | 6.4 | 0.17 | 1.5 |
| segnet | segnet | none | 0.9514 | 0.9157 | 0.9887 | 0.9500 | 0.9505 (40) | 29.4 | 3.7 | 0.31 | 3.6 |
| pspnet | pspnet | none | 0.9476 | 0.9090 | 0.9878 | 0.9480 | 0.9480 (50) | 46.6 | 7.7 | 0.43 | 3.5 |
| deeplabv3plus | deeplabv3plus | none | 0.9516 | 0.9160 | 0.9888 | 0.9518 | 0.9518 (50) | 40.3 | 7.7 | 0.21 | 2.1 |
| segformer_b1_mha | segformer-b1 | mha | 0.9053 | 0.8367 | 0.9770 | 0.9002 | 0.9009 (45) | 13.7 | 7.9 | 0.21 | 1.6 |
| segformer_b1_cla | segformer-b1 | cla | 0.9105 | 0.8456 | 0.9784 | 0.9067 | 0.9067 (50) | 11.8 | 9.3 | 0.23 | 1.8 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9427 | 0.9253 | 0.9733 | 0.9498 | 0.9511 (75) | 31.0 | 4.0 | 0.34 | 4.4 |
| fcn8s | fcn8s | none | 0.9771 | 0.9700 | 0.9896 | 0.9846 | 0.9846 (80) | 33.0 | 6.4 | 0.17 | 1.5 |
| segnet | segnet | none | 0.9750 | 0.9673 | 0.9886 | 0.9804 | 0.9805 (75) | 29.4 | 3.9 | 0.31 | 3.6 |
| pspnet | pspnet | none | 0.9789 | 0.9723 | 0.9904 | 0.9872 | 0.9872 (70) | 46.6 | 7.7 | 0.42 | 3.5 |
| deeplabv3plus | deeplabv3plus | none | 0.9790 | 0.9725 | 0.9904 | 0.9877 | 0.9877 (80) | 40.3 | 7.8 | 0.20 | 2.1 |
| segformer_b1_mha | segformer-b1 | mha | 0.9343 | 0.9146 | 0.9692 | 0.9407 | 0.9407 (80) | 13.7 | 8.0 | 0.21 | 1.6 |
| segformer_b1_cla | segformer-b1 | cla | 0.9339 | 0.9142 | 0.9690 | 0.9424 | 0.9424 (80) | 11.8 | 9.4 | 0.23 | 1.8 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.1554 | - | 0.7867 | 0.1647 | 0.1691 (95) | 31.0 | 4.1 | 0.18 | 4.5 |
| fcn8s | fcn8s | none | 0.7042 | - | 0.9320 | 0.6679 | 0.6719 (75) | 33.0 | 6.2 | 0.09 | 1.7 |
| segnet | segnet | none | 0.6279 | - | 0.9161 | 0.5907 | 0.5917 (80) | 29.5 | 3.9 | 0.16 | 3.6 |
| pspnet | pspnet | none | 0.7346 | - | 0.9398 | 0.6939 | 0.7036 (50) | 46.6 | 7.7 | 0.22 | 3.5 |
| deeplabv3plus | deeplabv3plus | none | 0.7588 | - | 0.9445 | 0.7377 | 0.7436 (75) | 40.4 | 7.8 | 0.11 | 2.1 |
| segformer_b1_mha | segformer-b1 | mha | 0.2401 | - | 0.7750 | 0.2055 | 0.2139 (75) | 13.7 | 8.2 | 0.11 | 1.7 |
| segformer_b1_cla | segformer-b1 | cla | 0.2487 | - | 0.7754 | 0.2518 | 0.2518 (100) | 11.8 | 9.7 | 0.12 | 2.0 |

## 02_conv_replace: Convolutions replaced by attention (--attn-mode replace)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9259 | 0.8717 | 0.9824 | 0.9205 | 0.9205 (50) | 31.0 | 3.9 | 0.35 | 4.4 |
| unet_rep_none_lv1 | unet | rep-none | 0.9139 | 0.8513 | 0.9793 | 0.9046 | 0.9046 (50) | 25.8 | 3.9 | 0.35 | 4.5 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9162 | 0.8551 | 0.9799 | 0.9077 | 0.9077 (50) | 34.2 | 5.0 | 0.38 | 4.7 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9261 | 0.8721 | 0.9825 | 0.9207 | 0.9207 (50) | 34.2 | 5.6 | 0.38 | 4.8 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9261 | 0.8721 | 0.9825 | 0.9182 | 0.9182 (50) | 34.2 | 5.7 | 0.38 | 4.8 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9181 | 0.8585 | 0.9804 | 0.9072 | 0.9072 (50) | 34.2 | 5.4 | 0.40 | 4.9 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.8731 | 0.7821 | 0.9683 | 0.8591 | 0.8591 (50) | 34.2 | 5.4 | 0.54 | 5.1 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.8967 | 0.8219 | 0.9748 | 0.8854 | 0.8854 (50) | 34.2 | 6.1 | 0.50 | 5.4 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8670 | 0.7719 | 0.9664 | 0.8547 | 0.8547 (50) | 20.0 | 4.3 | 0.36 | 4.9 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9089 | 0.8424 | 0.9782 | 0.9055 | 0.9055 (50) | 32.7 | 7.2 | 0.44 | 5.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9091 | 0.8429 | 0.9782 | 0.8995 | 0.8995 (50) | 32.7 | 8.6 | 0.46 | 6.2 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9074 | 0.8401 | 0.9777 | 0.8982 | 0.8982 (50) | 32.7 | 9.0 | 0.47 | 6.3 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.8964 | 0.8212 | 0.9748 | 0.8892 | 0.8892 (50) | 32.6 | 9.1 | 0.72 | 9.2 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.8528 | 0.7480 | 0.9623 | 0.8400 | 0.8400 (50) | 32.6 | 8.7 | 1.95 | 7.8 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.7918 | 0.6469 | 0.9432 | 0.7814 | 0.7814 (50) | 18.6 | 4.8 | 0.39 | 5.7 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.8889 | 0.8088 | 0.9726 | 0.8848 | 0.8848 (50) | 32.3 | 10.5 | 0.67 | 7.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.8827 | 0.7982 | 0.9710 | 0.8728 | 0.8728 (50) | 32.3 | 12.0 | 0.63 | 9.1 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.8841 | 0.8006 | 0.9714 | 0.8716 | 0.8724 (45) | 32.3 | 12.8 | 0.66 | 9.3 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6379 | 0.4010 | 0.8844 | 0.6351 | 0.6351 (50) | 18.2 | 6.1 | 0.58 | 10.4 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7742 | 0.6184 | 0.9371 | 0.7723 | 0.7723 (50) | 32.2 | 29.1 | 1.66 | 26.0 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7809 | 0.6292 | 0.9395 | 0.7773 | 0.7773 (50) | 32.2 | 26.6 | 1.79 | 27.0 |
| deeplabv3plus | deeplabv3plus | none | 0.9516 | 0.9160 | 0.9888 | 0.9518 | 0.9518 (50) | 40.3 | 7.7 | 0.21 | 2.1 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9517 | 0.9161 | 0.9888 | 0.9516 | 0.9522 (45) | 25.9 | 6.9 | 0.18 | 1.8 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9523 | 0.9171 | 0.9890 | 0.9525 | 0.9525 (40) | 26.4 | 7.7 | 0.20 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9521 | 0.9169 | 0.9889 | 0.9526 | 0.9526 (50) | 26.4 | 8.4 | 0.21 | 1.9 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9517 | 0.9162 | 0.9888 | 0.9517 | 0.9519 (40) | 26.4 | 8.0 | 0.22 | 2.0 |
| pspnet | pspnet | none | 0.9476 | 0.9090 | 0.9878 | 0.9480 | 0.9480 (50) | 46.6 | 7.7 | 0.43 | 3.5 |
| pspnet_rep_none | pspnet | rep-none | 0.9467 | 0.9075 | 0.9876 | 0.9474 | 0.9475 (45) | 26.7 | 6.6 | 0.23 | 2.7 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9470 | 0.9080 | 0.9877 | 0.9476 | 0.9476 (45) | 28.8 | 7.3 | 0.26 | 3.0 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9470 | 0.9080 | 0.9877 | 0.9469 | 0.9469 (50) | 28.8 | 8.0 | 0.28 | 3.3 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9427 | 0.9253 | 0.9733 | 0.9498 | 0.9511 (75) | 31.0 | 4.0 | 0.34 | 4.4 |
| unet_rep_none_lv1 | unet | rep-none | 0.9315 | 0.9111 | 0.9678 | 0.9379 | 0.9379 (80) | 25.8 | 4.0 | 0.35 | 4.5 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9332 | 0.9130 | 0.9687 | 0.9401 | 0.9401 (80) | 34.2 | 5.1 | 0.37 | 4.7 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9458 | 0.9293 | 0.9748 | 0.9593 | 0.9593 (80) | 34.2 | 5.5 | 0.38 | 4.8 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9459 | 0.9293 | 0.9749 | 0.9541 | 0.9541 (80) | 34.2 | 5.7 | 0.38 | 4.8 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9331 | 0.9131 | 0.9686 | 0.9412 | 0.9412 (80) | 34.2 | 5.5 | 0.39 | 4.9 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.9155 | 0.8907 | 0.9598 | 0.9190 | 0.9190 (80) | 34.2 | 5.6 | 0.53 | 5.1 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.9277 | 0.9061 | 0.9659 | 0.9338 | 0.9338 (80) | 34.2 | 6.2 | 0.52 | 5.4 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8943 | 0.8645 | 0.9489 | 0.8974 | 0.8974 (80) | 20.0 | 4.5 | 0.35 | 4.9 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9324 | 0.9122 | 0.9683 | 0.9462 | 0.9462 (80) | 32.7 | 7.2 | 0.44 | 5.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9290 | 0.9078 | 0.9666 | 0.9415 | 0.9415 (80) | 32.7 | 8.6 | 0.45 | 6.2 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9318 | 0.9113 | 0.9679 | 0.9407 | 0.9407 (80) | 32.7 | 9.0 | 0.46 | 6.3 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.9360 | 0.9167 | 0.9700 | 0.9495 | 0.9495 (80) | 32.6 | 9.1 | 0.71 | 9.2 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.9095 | 0.8833 | 0.9567 | 0.9142 | 0.9142 (80) | 32.6 | 8.7 | 2.07 | 7.8 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.8313 | 0.7895 | 0.9140 | 0.8300 | 0.8306 (65) | 18.6 | 4.8 | 0.38 | 5.7 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.9225 | 0.8995 | 0.9633 | 0.9354 | 0.9354 (80) | 32.3 | 10.6 | 0.66 | 7.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.9147 | 0.8898 | 0.9594 | 0.9357 | 0.9357 (80) | 32.3 | 12.2 | 0.62 | 9.1 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.9175 | 0.8931 | 0.9608 | 0.9299 | 0.9299 (80) | 32.3 | 12.9 | 0.64 | 9.3 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6725 | 0.6110 | 0.8124 | 0.6651 | 0.6651 (80) | 18.2 | 6.1 | 0.57 | 10.4 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.8339 | 0.7888 | 0.9166 | 0.8387 | 0.8387 (80) | 32.2 | 29.0 | 1.63 | 26.0 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.8210 | 0.7729 | 0.9094 | 0.8308 | 0.8308 (80) | 32.2 | 26.7 | 1.76 | 27.0 |
| deeplabv3plus | deeplabv3plus | none | 0.9790 | 0.9725 | 0.9904 | 0.9877 | 0.9877 (80) | 40.3 | 7.8 | 0.20 | 2.1 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9778 | 0.9708 | 0.9899 | 0.9884 | 0.9884 (80) | 25.9 | 6.9 | 0.18 | 1.8 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9785 | 0.9718 | 0.9902 | 0.9888 | 0.9899 (50) | 26.4 | 8.0 | 0.20 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9781 | 0.9712 | 0.9900 | 0.9885 | 0.9891 (70) | 26.4 | 8.5 | 0.21 | 1.9 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9778 | 0.9709 | 0.9899 | 0.9884 | 0.9886 (75) | 26.4 | 8.4 | 0.22 | 2.0 |
| pspnet | pspnet | none | 0.9789 | 0.9723 | 0.9904 | 0.9872 | 0.9872 (70) | 46.6 | 7.7 | 0.42 | 3.5 |
| pspnet_rep_none | pspnet | rep-none | 0.9776 | 0.9706 | 0.9898 | 0.9866 | 0.9869 (75) | 26.7 | 6.5 | 0.23 | 2.7 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9788 | 0.9721 | 0.9903 | 0.9860 | 0.9891 (50) | 28.8 | 7.6 | 0.26 | 3.0 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9785 | 0.9717 | 0.9902 | 0.9901 | 0.9903 (60) | 28.8 | 8.0 | 0.27 | 3.3 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.1554 | - | 0.7867 | 0.1647 | 0.1691 (95) | 31.0 | 4.1 | 0.18 | 4.5 |
| unet_rep_none_lv1 | unet | rep-none | 0.1612 | - | 0.7810 | 0.1676 | 0.1676 (100) | 25.8 | 4.1 | 0.18 | 4.5 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.1174 | - | 0.7638 | 0.1107 | 0.1107 (100) | 34.2 | 5.2 | 0.19 | 4.7 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.1459 | - | 0.7824 | 0.1389 | 0.1389 (100) | 34.2 | 5.8 | 0.19 | 4.9 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.1746 | - | 0.7841 | 0.1803 | 0.1803 (100) | 34.2 | 5.9 | 0.19 | 4.9 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.0953 | - | 0.7523 | 0.0818 | 0.0818 (100) | 34.2 | 5.7 | 0.20 | 4.9 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.1009 | - | 0.7528 | 0.0880 | 0.0916 (85) | 34.2 | 5.9 | 0.27 | 5.2 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.0892 | - | 0.7483 | 0.0877 | 0.0885 (90) | 34.2 | 6.4 | 0.27 | 5.4 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.1336 | - | 0.7664 | 0.1408 | 0.1408 (100) | 20.0 | 4.5 | 0.18 | 4.9 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.1042 | - | 0.7531 | 0.0950 | 0.0950 (100) | 32.7 | 7.3 | 0.22 | 5.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.1243 | - | 0.7616 | 0.1238 | 0.1276 (95) | 32.7 | 8.6 | 0.23 | 6.3 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.1701 | - | 0.7734 | 0.1691 | 0.1724 (95) | 32.7 | 9.4 | 0.24 | 6.4 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.1227 | - | 0.7602 | 0.1162 | 0.1162 (100) | 32.7 | 9.4 | 0.36 | 9.3 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.1009 | - | 0.7500 | 0.1065 | 0.1065 (100) | 32.6 | 9.0 | 0.91 | 7.8 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.0756 | - | 0.7466 | 0.0755 | 0.0773 (95) | 18.6 | 5.0 | 0.19 | 5.8 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.1543 | - | 0.7609 | 0.1382 | 0.1447 (95) | 32.3 | 10.6 | 0.34 | 7.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.1735 | - | 0.7647 | 0.1645 | 0.1645 (100) | 32.3 | 12.2 | 0.31 | 9.2 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.1775 | - | 0.7672 | 0.1795 | 0.1795 (100) | 32.3 | 13.0 | 0.33 | 9.4 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.0388 | - | 0.7346 | 0.0389 | 0.0394 (40) | 18.2 | 6.1 | 0.29 | 10.4 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.0959 | - | 0.7203 | 0.0877 | 0.0940 (80) | 32.2 | 29.1 | 0.81 | 26.1 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.0927 | - | 0.7190 | 0.0926 | 0.1050 (80) | 32.2 | 26.9 | 0.88 | 27.0 |
| deeplabv3plus | deeplabv3plus | none | 0.7588 | - | 0.9445 | 0.7377 | 0.7436 (75) | 40.4 | 7.8 | 0.11 | 2.1 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.6924 | - | 0.9298 | 0.6608 | 0.6693 (45) | 25.9 | 7.0 | 0.10 | 1.9 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.7526 | - | 0.9435 | 0.7356 | 0.7413 (60) | 26.4 | 8.2 | 0.11 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.7568 | - | 0.9441 | 0.7311 | 0.7453 (80) | 26.4 | 8.5 | 0.11 | 2.0 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.7524 | - | 0.9432 | 0.7442 | 0.7442 (100) | 26.4 | 8.6 | 0.12 | 2.0 |
| pspnet | pspnet | none | 0.7346 | - | 0.9398 | 0.6939 | 0.7036 (50) | 46.6 | 7.7 | 0.22 | 3.5 |
| pspnet_rep_none | pspnet | rep-none | 0.6763 | - | 0.9263 | 0.6480 | 0.6528 (55) | 26.7 | 6.5 | 0.12 | 2.9 |
| pspnet_rep_mha | pspnet | rep-mha | 0.7511 | - | 0.9428 | 0.7323 | 0.7593 (70) | 28.8 | 7.5 | 0.14 | 3.2 |
| pspnet_rep_cla | pspnet | rep-cla | 0.7556 | - | 0.9432 | 0.7308 | 0.7622 (65) | 28.8 | 8.1 | 0.14 | 3.4 |

## 03_attention_insert: Attention added after the convolutions (--attn-mode insert)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9259 | 0.8717 | 0.9824 | 0.9205 | 0.9205 (50) | 31.0 | 3.9 | 0.35 | 4.4 |
| unet_mha | unet | mha | 0.9282 | 0.8757 | 0.9830 | 0.9265 | 0.9265 (50) | 43.7 | 4.4 | 0.38 | 4.7 |
| unet_mhla | unet | mhla | 0.9328 | 0.8836 | 0.9841 | 0.9320 | 0.9320 (50) | 43.7 | 4.7 | 0.38 | 4.8 |
| unet_cla | unet | cla | 0.9335 | 0.8849 | 0.9843 | 0.9317 | 0.9317 (50) | 43.7 | 4.8 | 0.38 | 4.8 |
| unet_kvt | unet | kvt-top64 | 0.9281 | 0.8756 | 0.9830 | 0.9242 | 0.9242 (50) | 43.7 | 4.8 | 0.39 | 4.8 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9280 | 0.8754 | 0.9829 | 0.9217 | 0.9217 (50) | 43.7 | 4.7 | 0.43 | 4.9 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9261 | 0.8722 | 0.9824 | 0.9200 | 0.9200 (50) | 43.7 | 5.1 | 0.44 | 5.1 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9296 | 0.8783 | 0.9833 | 0.9258 | 0.9258 (50) | 47.6 | 6.9 | 0.49 | 5.9 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9326 | 0.8834 | 0.9840 | 0.9316 | 0.9316 (50) | 47.6 | 7.2 | 0.48 | 6.3 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9327 | 0.8836 | 0.9841 | 0.9297 | 0.9297 (50) | 47.6 | 7.4 | 0.48 | 6.4 |
| deeplabv3plus | deeplabv3plus | none | 0.9516 | 0.9160 | 0.9888 | 0.9518 | 0.9518 (50) | 40.3 | 7.7 | 0.21 | 2.1 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9513 | 0.9155 | 0.9888 | 0.9523 | 0.9523 (50) | 41.1 | 8.0 | 0.22 | 2.1 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9508 | 0.9147 | 0.9886 | 0.9522 | 0.9522 (50) | 41.1 | 8.2 | 0.22 | 2.1 |
| pspnet | pspnet | none | 0.9476 | 0.9090 | 0.9878 | 0.9480 | 0.9480 (50) | 46.6 | 7.7 | 0.43 | 3.5 |
| pspnet_mha | pspnet | mha | 0.9482 | 0.9100 | 0.9880 | 0.9488 | 0.9488 (50) | 49.8 | 8.3 | 0.45 | 3.5 |
| pspnet_cla | pspnet | cla | 0.9484 | 0.9104 | 0.9880 | 0.9488 | 0.9488 (50) | 49.8 | 8.3 | 0.46 | 3.5 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9283 | 0.8760 | 0.9830 | 0.9209 | 0.9209 (50) | 43.7 | 5.0 | 0.44 | 4.7 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9427 | 0.9253 | 0.9733 | 0.9498 | 0.9511 (75) | 31.0 | 4.0 | 0.34 | 4.4 |
| unet_mha | unet | mha | 0.9445 | 0.9277 | 0.9741 | 0.9532 | 0.9532 (80) | 43.7 | 4.5 | 0.37 | 4.7 |
| unet_mhla | unet | mhla | 0.9525 | 0.9380 | 0.9780 | 0.9634 | 0.9652 (75) | 43.7 | 4.8 | 0.38 | 4.8 |
| unet_cla | unet | cla | 0.9517 | 0.9370 | 0.9776 | 0.9633 | 0.9633 (80) | 43.7 | 4.8 | 0.38 | 4.8 |
| unet_kvt | unet | kvt-top64 | 0.9415 | 0.9239 | 0.9727 | 0.9534 | 0.9534 (80) | 43.7 | 4.9 | 0.39 | 4.8 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9420 | 0.9244 | 0.9729 | 0.9473 | 0.9473 (80) | 43.7 | 5.0 | 0.43 | 4.9 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9432 | 0.9260 | 0.9735 | 0.9499 | 0.9499 (80) | 43.7 | 5.2 | 0.43 | 5.1 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9510 | 0.9360 | 0.9773 | 0.9541 | 0.9555 (70) | 47.6 | 6.8 | 0.48 | 5.9 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9537 | 0.9395 | 0.9785 | 0.9592 | 0.9592 (80) | 47.6 | 7.3 | 0.48 | 6.3 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9536 | 0.9393 | 0.9785 | 0.9628 | 0.9628 (80) | 47.6 | 7.5 | 0.48 | 6.4 |
| deeplabv3plus | deeplabv3plus | none | 0.9790 | 0.9725 | 0.9904 | 0.9877 | 0.9877 (80) | 40.3 | 7.8 | 0.20 | 2.1 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9773 | 0.9702 | 0.9896 | 0.9872 | 0.9881 (65) | 41.1 | 8.0 | 0.22 | 2.1 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9785 | 0.9718 | 0.9902 | 0.9868 | 0.9870 (75) | 41.1 | 8.3 | 0.22 | 2.1 |
| pspnet | pspnet | none | 0.9789 | 0.9723 | 0.9904 | 0.9872 | 0.9872 (70) | 46.6 | 7.7 | 0.42 | 3.5 |
| pspnet_mha | pspnet | mha | 0.9791 | 0.9726 | 0.9905 | 0.9869 | 0.9882 (65) | 49.8 | 8.3 | 0.45 | 3.5 |
| pspnet_cla | pspnet | cla | 0.9789 | 0.9723 | 0.9904 | 0.9890 | 0.9890 (80) | 49.8 | 8.4 | 0.45 | 3.5 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9420 | 0.9245 | 0.9730 | 0.9452 | 0.9459 (70) | 43.7 | 5.0 | 0.43 | 4.7 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.1554 | - | 0.7867 | 0.1647 | 0.1691 (95) | 31.0 | 4.1 | 0.18 | 4.5 |
| unet_mha | unet | mha | 0.1250 | - | 0.7641 | 0.1097 | 0.1107 (85) | 43.7 | 4.7 | 0.19 | 4.7 |
| unet_mhla | unet | mhla | 0.1934 | - | 0.7877 | 0.1810 | 0.1822 (95) | 43.7 | 5.0 | 0.19 | 4.8 |
| unet_cla | unet | cla | 0.1487 | - | 0.7789 | 0.1600 | 0.1612 (95) | 43.7 | 5.1 | 0.20 | 4.8 |
| unet_kvt | unet | kvt-top64 | 0.1173 | - | 0.7679 | 0.0970 | 0.0994 (90) | 43.7 | 5.1 | 0.20 | 4.8 |
| unet_convnn | unet | convnn-k9-depthwise | 0.1241 | - | 0.7677 | 0.1187 | 0.1189 (95) | 43.7 | 5.1 | 0.22 | 5.0 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.1276 | - | 0.7712 | 0.1230 | 0.1230 (100) | 43.7 | 5.4 | 0.23 | 5.1 |
| unet_mha_lv3 | unet | mha-lv3 | 0.1764 | - | 0.7839 | 0.1696 | 0.1794 (85) | 47.6 | 7.3 | 0.25 | 5.9 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.1966 | - | 0.7919 | 0.1844 | 0.1844 (100) | 47.6 | 7.4 | 0.24 | 6.3 |
| unet_cla_lv3 | unet | cla-lv3 | 0.1944 | - | 0.7896 | 0.1949 | 0.1954 (95) | 47.6 | 7.7 | 0.25 | 6.4 |
| deeplabv3plus | deeplabv3plus | none | 0.7588 | - | 0.9445 | 0.7377 | 0.7436 (75) | 40.4 | 7.8 | 0.11 | 2.1 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.7565 | - | 0.9427 | 0.7507 | 0.7552 (65) | 41.2 | 8.4 | 0.11 | 2.2 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.7608 | - | 0.9439 | 0.7499 | 0.7506 (95) | 41.2 | 8.7 | 0.12 | 2.2 |
| pspnet | pspnet | none | 0.7346 | - | 0.9398 | 0.6939 | 0.7036 (50) | 46.6 | 7.7 | 0.22 | 3.5 |
| pspnet_mha | pspnet | mha | 0.7500 | - | 0.9425 | 0.7092 | 0.7303 (50) | 49.8 | 8.5 | 0.23 | 3.5 |
| pspnet_cla | pspnet | cla | 0.7497 | - | 0.9418 | 0.7101 | 0.7149 (50) | 49.8 | 8.5 | 0.24 | 3.6 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.1285 | - | 0.7670 | 0.1230 | 0.1238 (95) | 43.7 | 5.6 | 0.23 | 4.7 |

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

## 05_cla_ablations: CLA ablations (SegFormer-B1 and U-Net with CLA stages)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_cla | segformer-b1 | cla | 0.9105 | 0.8456 | 0.9784 | 0.9067 | 0.9067 (50) | 11.8 | 9.3 | 0.23 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9141 | 0.8516 | 0.9794 | 0.9091 | 0.9091 (50) | 11.8 | 9.0 | 0.23 | 1.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9143 | 0.8519 | 0.9794 | 0.9065 | 0.9065 (50) | 11.8 | 9.8 | 0.24 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9124 | 0.8487 | 0.9789 | 0.9042 | 0.9042 (50) | 11.8 | 11.5 | 0.28 | 2.2 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9096 | 0.8439 | 0.9781 | 0.9076 | 0.9076 (50) | 11.8 | 11.8 | 0.27 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9115 | 0.8472 | 0.9787 | 0.9081 | 0.9081 (50) | 11.8 | 12.3 | 0.27 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9107 | 0.8458 | 0.9785 | 0.9111 | 0.9111 (50) | 11.8 | 10.0 | 0.25 | 1.9 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9081 | 0.8415 | 0.9778 | 0.9050 | 0.9050 (50) | 11.8 | 12.7 | 0.29 | 2.0 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9094 | 0.8437 | 0.9781 | 0.9068 | 0.9068 (50) | 16.4 | 9.7 | 0.23 | 1.8 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9122 | 0.8484 | 0.9789 | 0.9075 | 0.9075 (50) | 11.8 | 9.8 | 0.23 | 1.9 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9074 | 0.8401 | 0.9777 | 0.8982 | 0.8982 (50) | 32.7 | 9.0 | 0.47 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9070 | 0.8394 | 0.9776 | 0.9017 | 0.9017 (50) | 32.7 | 8.8 | 0.47 | 6.3 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9111 | 0.8464 | 0.9787 | 0.9053 | 0.9053 (50) | 32.7 | 9.3 | 0.49 | 6.3 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9111 | 0.8465 | 0.9787 | 0.9034 | 0.9034 (50) | 32.7 | 11.1 | 0.49 | 6.4 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9280 | 0.8753 | 0.9829 | 0.9253 | 0.9253 (50) | 32.7 | 9.5 | 0.49 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9259 | 0.8717 | 0.9824 | 0.9221 | 0.9221 (50) | 32.7 | 11.6 | 0.50 | 6.6 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9054 | 0.8367 | 0.9771 | 0.8987 | 0.8987 (50) | 32.7 | 8.9 | 0.47 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9051 | 0.8361 | 0.9770 | 0.8924 | 0.8924 (50) | 20.0 | 6.3 | 0.39 | 5.3 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_cla | segformer-b1 | cla | 0.9339 | 0.9142 | 0.9690 | 0.9424 | 0.9424 (80) | 11.8 | 9.4 | 0.23 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9353 | 0.9159 | 0.9696 | 0.9426 | 0.9426 (80) | 11.8 | 10.3 | 0.29 | 1.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9382 | 0.9196 | 0.9711 | 0.9384 | 0.9398 (75) | 11.8 | 11.3 | 0.33 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9315 | 0.9112 | 0.9678 | 0.9409 | 0.9414 (75) | 11.8 | 13.2 | 0.38 | 2.2 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9323 | 0.9121 | 0.9682 | 0.9346 | 0.9346 (80) | 11.8 | 13.6 | 0.37 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9309 | 0.9102 | 0.9675 | 0.9415 | 0.9415 (80) | 11.8 | 13.5 | 0.36 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9381 | 0.9194 | 0.9711 | 0.9442 | 0.9452 (70) | 11.8 | 10.0 | 0.27 | 1.9 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9346 | 0.9149 | 0.9693 | 0.9367 | 0.9385 (75) | 11.8 | 12.8 | 0.28 | 2.0 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9384 | 0.9198 | 0.9712 | 0.9486 | 0.9486 (80) | 16.4 | 9.6 | 0.23 | 1.8 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9345 | 0.9149 | 0.9693 | 0.9417 | 0.9436 (65) | 11.8 | 9.9 | 0.23 | 1.9 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9318 | 0.9113 | 0.9679 | 0.9407 | 0.9407 (80) | 32.7 | 9.0 | 0.46 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9292 | 0.9082 | 0.9667 | 0.9393 | 0.9393 (80) | 32.7 | 8.7 | 0.46 | 6.3 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9315 | 0.9111 | 0.9678 | 0.9407 | 0.9407 (80) | 32.7 | 9.4 | 0.49 | 6.3 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9279 | 0.9064 | 0.9661 | 0.9421 | 0.9421 (80) | 32.7 | 11.0 | 0.48 | 6.4 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9471 | 0.9311 | 0.9753 | 0.9530 | 0.9530 (80) | 32.7 | 9.5 | 0.48 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9452 | 0.9287 | 0.9744 | 0.9547 | 0.9547 (80) | 32.7 | 11.9 | 0.50 | 6.6 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9298 | 0.9088 | 0.9670 | 0.9408 | 0.9408 (80) | 32.7 | 8.9 | 0.46 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9348 | 0.9153 | 0.9694 | 0.9443 | 0.9443 (80) | 20.0 | 6.3 | 0.39 | 5.3 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_cla | segformer-b1 | cla | 0.2487 | - | 0.7754 | 0.2518 | 0.2518 (100) | 11.8 | 9.7 | 0.12 | 2.0 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.2414 | - | 0.7740 | 0.2273 | 0.2273 (100) | 11.8 | 9.4 | 0.12 | 1.9 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.2468 | - | 0.7773 | 0.2411 | 0.2411 (100) | 11.8 | 10.1 | 0.13 | 2.0 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.2296 | - | 0.7695 | 0.2215 | 0.2388 (85) | 11.8 | 12.0 | 0.14 | 2.4 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.2338 | - | 0.7707 | 0.2416 | 0.2416 (100) | 11.8 | 12.5 | 0.14 | 2.1 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.2306 | - | 0.7683 | 0.2469 | 0.2489 (95) | 11.8 | 12.2 | 0.14 | 2.2 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.2586 | - | 0.7808 | 0.2440 | 0.2440 (100) | 11.8 | 10.4 | 0.13 | 2.1 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.2529 | - | 0.7799 | 0.2696 | 0.2696 (100) | 11.8 | 13.1 | 0.15 | 2.1 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.2300 | - | 0.7679 | 0.2357 | 0.2357 (100) | 16.4 | 10.0 | 0.12 | 1.9 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.2403 | - | 0.7735 | 0.2450 | 0.2450 (100) | 11.8 | 10.0 | 0.12 | 2.0 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.1701 | - | 0.7734 | 0.1691 | 0.1724 (95) | 32.7 | 9.4 | 0.24 | 6.4 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.1428 | - | 0.7663 | 0.1561 | 0.1577 (95) | 32.7 | 9.0 | 0.24 | 6.4 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.1420 | - | 0.7687 | 0.1425 | 0.1425 (100) | 32.7 | 9.6 | 0.25 | 6.4 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.1285 | - | 0.7676 | 0.1204 | 0.1204 (100) | 32.7 | 11.4 | 0.25 | 6.5 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.1663 | - | 0.7764 | 0.1650 | 0.1675 (95) | 32.7 | 9.7 | 0.24 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.1295 | - | 0.7706 | 0.1270 | 0.1307 (90) | 32.7 | 12.0 | 0.25 | 6.6 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.1536 | - | 0.7733 | 0.1586 | 0.1586 (100) | 32.7 | 9.1 | 0.24 | 6.4 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.1652 | - | 0.7692 | 0.1681 | 0.1692 (95) | 20.0 | 6.2 | 0.20 | 5.3 |

## 06_resolution: 512 px training (batch 8)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet_512 | unet | none | 0.9043 | 0.8349 | 0.9768 | 0.8952 | 0.8952 (50) | 31.0 | 9.3 | 1.35 | 12.1 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.8742 | 0.7834 | 0.9689 | 0.8659 | 0.8661 (45) | 32.3 | 71.3 | 3.91 | 18.5 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8685 | 0.7738 | 0.9673 | 0.8671 | 0.8671 (50) | 32.3 | 28.9 | 2.47 | 21.8 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7493 | 0.5768 | 0.9293 | 0.7508 | 0.7508 (50) | 32.2 | 101.5 | 10.87 | 14.5 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.9190 | 0.8600 | 0.9806 | 0.9127 | 0.9127 (50) | 13.7 | 8.1 | 0.52 | 2.9 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9295 | 0.8780 | 0.9833 | 0.9230 | 0.9253 (45) | 11.8 | 9.2 | 0.55 | 3.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9285 | 0.8762 | 0.9830 | 0.9223 | 0.9223 (50) | 11.8 | 10.0 | 0.58 | 3.5 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet_512 | unet | none | 0.9248 | 0.9024 | 0.9645 | 0.9342 | 0.9342 (80) | 31.0 | 9.2 | 1.32 | 12.1 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.9075 | 0.8798 | 0.9561 | 0.9212 | 0.9212 (80) | 32.3 | 71.3 | 3.83 | 18.5 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8827 | 0.8486 | 0.9432 | 0.8944 | 0.8944 (80) | 32.3 | 28.9 | 2.42 | 21.8 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7152 | 0.6439 | 0.8460 | 0.6951 | 0.6951 (80) | 32.2 | 101.5 | 10.69 | 14.5 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.9373 | 0.9184 | 0.9706 | 0.9469 | 0.9469 (80) | 13.7 | 8.5 | 0.51 | 2.9 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9474 | 0.9313 | 0.9756 | 0.9554 | 0.9579 (70) | 11.8 | 9.7 | 0.56 | 3.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9458 | 0.9294 | 0.9748 | 0.9551 | 0.9562 (75) | 11.8 | 9.7 | 0.57 | 3.5 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet_512 | unet | none | 0.1136 | - | 0.7717 | 0.1024 | 0.1025 (90) | 31.0 | 9.1 | 0.67 | 12.1 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.0881 | - | 0.7353 | 0.0925 | 0.0941 (90) | 32.3 | 71.6 | 1.92 | 18.6 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.1291 | - | 0.7463 | 0.1387 | 0.1387 (100) | 32.3 | 29.1 | 1.22 | 21.9 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.0878 | - | 0.7221 | 0.0924 | 0.0924 (100) | 32.2 | 101.6 | 5.31 | 14.6 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.2407 | - | 0.7743 | 0.2133 | 0.2133 (100) | 13.7 | 8.5 | 0.28 | 3.2 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.2665 | - | 0.7805 | 0.2835 | 0.2840 (95) | 11.8 | 9.8 | 0.29 | 3.7 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.2697 | - | 0.7840 | 0.2481 | 0.2535 (95) | 11.8 | 10.1 | 0.31 | 3.8 |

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
