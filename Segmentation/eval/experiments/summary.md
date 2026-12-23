# Segmentation experiments

Test split at each image's original resolution (VOC: val). fg IoU: foreground IoU (CUB, Pets). ms/img: inference, batch 1. train h: training time without validation. peak GiB: training memory.

## 01_baselines: Classic models without attention, and SegFormer-B1

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9265 | 0.8728 | 0.9825 | 0.9216 | 0.9216 (50) | 31.0 | 3.9 | 0.35 | 4.4 |
| fcn8s | fcn8s | none | 0.9428 | 0.9007 | 0.9866 | 0.9432 | 0.9432 (50) | 33.0 | 6.3 | 0.17 | 1.5 |
| segnet | segnet | none | 0.9514 | 0.9157 | 0.9887 | 0.9492 | 0.9492 (50) | 29.4 | 3.7 | 0.31 | 3.6 |
| pspnet | pspnet | none | 0.9475 | 0.9089 | 0.9878 | 0.9476 | 0.9476 (50) | 46.6 | 7.7 | 0.42 | 3.5 |
| deeplabv3plus | deeplabv3plus | none | 0.9517 | 0.9161 | 0.9888 | 0.9511 | 0.9511 (50) | 40.3 | 7.7 | 0.21 | 2.1 |
| segformer_b1_mha | segformer-b1 | mha | 0.7476 | 0.5755 | 0.9277 | 0.7387 | 0.7387 (50) | 15.1 | 7.3 | 0.19 | 1.6 |
| segformer_b1_cla | segformer-b1 | cla | 0.9012 | 0.8296 | 0.9759 | 0.8993 | 0.8993 (50) | 11.8 | 9.2 | 0.23 | 1.8 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9426 | 0.9252 | 0.9732 | 0.9489 | 0.9497 (75) | 31.0 | 4.0 | 0.34 | 4.4 |
| fcn8s | fcn8s | none | 0.9771 | 0.9699 | 0.9895 | 0.9845 | 0.9845 (80) | 33.0 | 6.2 | 0.16 | 1.5 |
| segnet | segnet | none | 0.9745 | 0.9666 | 0.9884 | 0.9819 | 0.9822 (75) | 29.4 | 3.8 | 0.30 | 3.6 |
| pspnet | pspnet | none | 0.9790 | 0.9725 | 0.9904 | 0.9877 | 0.9877 (80) | 46.6 | 7.6 | 0.41 | 3.5 |
| deeplabv3plus | deeplabv3plus | none | 0.9789 | 0.9723 | 0.9904 | 0.9876 | 0.9877 (75) | 40.3 | 7.7 | 0.21 | 2.1 |
| segformer_b1_mha | segformer-b1 | mha | 0.7958 | 0.7476 | 0.8933 | 0.7947 | 0.7968 (60) | 15.1 | 7.3 | 0.19 | 1.6 |
| segformer_b1_cla | segformer-b1 | cla | 0.9175 | 0.8935 | 0.9607 | 0.9206 | 0.9208 (70) | 11.8 | 9.3 | 0.23 | 1.8 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.1543 | - | 0.7859 | 0.1561 | 0.1561 (100) | 31.0 | 4.1 | 0.18 | 4.5 |
| fcn8s | fcn8s | none | 0.7063 | - | 0.9321 | 0.6642 | 0.6770 (75) | 33.0 | 6.4 | 0.09 | 1.7 |
| segnet | segnet | none | 0.6342 | - | 0.9174 | 0.6099 | 0.6124 (85) | 29.5 | 3.9 | 0.16 | 3.6 |
| pspnet | pspnet | none | 0.7355 | - | 0.9402 | 0.6970 | 0.7054 (50) | 46.6 | 7.7 | 0.21 | 3.5 |
| deeplabv3plus | deeplabv3plus | none | 0.7612 | - | 0.9449 | 0.7404 | 0.7513 (60) | 40.4 | 7.8 | 0.11 | 2.1 |
| segformer_b1_mha | segformer-b1 | mha | 0.0473 | - | 0.7351 | 0.0423 | 0.0426 (95) | 15.1 | 7.3 | 0.10 | 1.7 |
| segformer_b1_cla | segformer-b1 | cla | 0.1725 | - | 0.7378 | 0.1767 | 0.1851 (75) | 11.8 | 9.4 | 0.12 | 2.0 |

## 02_conv_replace: Convolutions replaced by attention (--attn-mode replace)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9265 | 0.8728 | 0.9825 | 0.9216 | 0.9216 (50) | 31.0 | 3.9 | 0.35 | 4.4 |
| unet_rep_none_lv1 | unet | rep-none | 0.9142 | 0.8519 | 0.9794 | 0.9055 | 0.9055 (50) | 25.8 | 3.9 | 0.35 | 4.5 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9138 | 0.8512 | 0.9792 | 0.9025 | 0.9025 (50) | 34.2 | 5.0 | 0.38 | 4.7 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9260 | 0.8720 | 0.9824 | 0.9192 | 0.9192 (50) | 34.2 | 5.4 | 0.37 | 4.8 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9261 | 0.8722 | 0.9824 | 0.9185 | 0.9185 (50) | 34.2 | 5.6 | 0.38 | 4.8 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9158 | 0.8546 | 0.9797 | 0.9041 | 0.9041 (50) | 34.2 | 5.3 | 0.39 | 4.9 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.8579 | 0.7570 | 0.9635 | 0.8477 | 0.8477 (50) | 34.2 | 5.5 | 0.53 | 5.1 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.8954 | 0.8201 | 0.9742 | 0.8854 | 0.8854 (50) | 34.2 | 6.0 | 0.50 | 5.4 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8666 | 0.7713 | 0.9663 | 0.8539 | 0.8539 (50) | 20.0 | 4.2 | 0.35 | 4.9 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9088 | 0.8426 | 0.9780 | 0.9039 | 0.9039 (50) | 32.7 | 7.3 | 0.44 | 5.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9070 | 0.8395 | 0.9776 | 0.9039 | 0.9039 (50) | 32.7 | 8.5 | 0.45 | 6.2 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9050 | 0.8360 | 0.9770 | 0.8974 | 0.8974 (50) | 32.7 | 8.9 | 0.46 | 6.3 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.8994 | 0.8264 | 0.9755 | 0.8899 | 0.8899 (50) | 32.6 | 9.7 | 0.71 | 9.2 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.8885 | 0.8080 | 0.9725 | 0.8796 | 0.8796 (50) | 32.6 | 9.0 | 1.90 | 7.8 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.7933 | 0.6495 | 0.9437 | 0.7817 | 0.7817 (50) | 18.6 | 4.7 | 0.38 | 5.7 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.8982 | 0.8245 | 0.9752 | 0.8884 | 0.8884 (50) | 32.3 | 10.4 | 0.67 | 7.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.8830 | 0.7990 | 0.9708 | 0.8720 | 0.8720 (50) | 32.3 | 12.3 | 0.63 | 9.1 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.8852 | 0.8027 | 0.9715 | 0.8747 | 0.8747 (50) | 32.3 | 13.1 | 0.66 | 9.3 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6384 | 0.4017 | 0.8849 | 0.6349 | 0.6349 (50) | 18.2 | 6.2 | 0.58 | 10.4 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7636 | 0.6010 | 0.9335 | 0.7617 | 0.7617 (50) | 32.2 | 29.2 | 1.66 | 26.0 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7644 | 0.6025 | 0.9337 | 0.7607 | 0.7607 (50) | 32.2 | 26.6 | 1.79 | 27.0 |
| deeplabv3plus | deeplabv3plus | none | 0.9517 | 0.9161 | 0.9888 | 0.9511 | 0.9511 (50) | 40.3 | 7.7 | 0.21 | 2.1 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9518 | 0.9164 | 0.9888 | 0.9509 | 0.9519 (45) | 25.9 | 7.0 | 0.18 | 1.8 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9521 | 0.9168 | 0.9889 | 0.9521 | 0.9521 (50) | 26.4 | 7.8 | 0.20 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9516 | 0.9160 | 0.9888 | 0.9518 | 0.9518 (50) | 26.4 | 8.5 | 0.21 | 1.9 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9521 | 0.9168 | 0.9889 | 0.9520 | 0.9520 (50) | 26.4 | 8.3 | 0.22 | 2.0 |
| pspnet | pspnet | none | 0.9475 | 0.9089 | 0.9878 | 0.9476 | 0.9476 (50) | 46.6 | 7.7 | 0.42 | 3.5 |
| pspnet_rep_none | pspnet | rep-none | 0.9468 | 0.9077 | 0.9876 | 0.9473 | 0.9475 (45) | 26.7 | 6.5 | 0.22 | 2.7 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9473 | 0.9086 | 0.9878 | 0.9478 | 0.9478 (50) | 28.8 | 7.5 | 0.26 | 3.0 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9470 | 0.9079 | 0.9877 | 0.9476 | 0.9476 (50) | 28.8 | 7.9 | 0.27 | 3.3 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9426 | 0.9252 | 0.9732 | 0.9489 | 0.9497 (75) | 31.0 | 4.0 | 0.34 | 4.4 |
| unet_rep_none_lv1 | unet | rep-none | 0.9306 | 0.9099 | 0.9673 | 0.9355 | 0.9355 (80) | 25.8 | 4.0 | 0.35 | 4.5 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.9334 | 0.9133 | 0.9688 | 0.9390 | 0.9390 (80) | 34.2 | 5.2 | 0.37 | 4.7 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.9457 | 0.9291 | 0.9748 | 0.9556 | 0.9556 (80) | 34.2 | 5.5 | 0.37 | 4.8 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.9448 | 0.9281 | 0.9743 | 0.9562 | 0.9562 (80) | 34.2 | 5.8 | 0.38 | 4.8 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.9348 | 0.9153 | 0.9694 | 0.9348 | 0.9348 (80) | 34.2 | 5.3 | 0.39 | 4.9 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.9093 | 0.8831 | 0.9566 | 0.9087 | 0.9118 (70) | 34.2 | 5.6 | 0.54 | 5.1 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.9156 | 0.8910 | 0.9598 | 0.9185 | 0.9214 (70) | 34.2 | 6.1 | 0.51 | 5.4 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.8943 | 0.8645 | 0.9489 | 0.8974 | 0.8974 (80) | 20.0 | 4.4 | 0.35 | 4.9 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.9379 | 0.9193 | 0.9709 | 0.9479 | 0.9493 (75) | 32.7 | 7.3 | 0.44 | 5.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.9301 | 0.9093 | 0.9671 | 0.9402 | 0.9402 (80) | 32.7 | 8.5 | 0.45 | 6.2 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9326 | 0.9124 | 0.9683 | 0.9404 | 0.9404 (80) | 32.7 | 9.0 | 0.46 | 6.3 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.9378 | 0.9191 | 0.9708 | 0.9412 | 0.9417 (75) | 32.6 | 9.2 | 0.71 | 9.2 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.9109 | 0.8852 | 0.9575 | 0.9207 | 0.9207 (80) | 32.6 | 8.8 | 1.95 | 7.8 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.8313 | 0.7895 | 0.9140 | 0.8300 | 0.8306 (65) | 18.6 | 4.8 | 0.38 | 5.7 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.9081 | 0.8816 | 0.9561 | 0.9201 | 0.9201 (80) | 32.3 | 10.4 | 0.66 | 7.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.9101 | 0.8840 | 0.9571 | 0.9236 | 0.9236 (80) | 32.3 | 12.1 | 0.62 | 9.1 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.9035 | 0.8757 | 0.9537 | 0.9170 | 0.9170 (80) | 32.3 | 12.8 | 0.64 | 9.3 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.6818 | 0.6200 | 0.8192 | 0.6744 | 0.6744 (80) | 18.2 | 6.2 | 0.57 | 10.4 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.7884 | 0.7339 | 0.8904 | 0.7809 | 0.7827 (75) | 32.2 | 46.5 | 1.63 | 26.0 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.7582 | 0.6973 | 0.8723 | 0.7490 | 0.7490 (80) | 32.2 | 26.7 | 1.76 | 27.0 |
| deeplabv3plus | deeplabv3plus | none | 0.9789 | 0.9723 | 0.9904 | 0.9876 | 0.9877 (75) | 40.3 | 7.7 | 0.21 | 2.1 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.9782 | 0.9714 | 0.9901 | 0.9878 | 0.9878 (80) | 25.9 | 6.9 | 0.21 | 1.8 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.9788 | 0.9721 | 0.9903 | 0.9892 | 0.9892 (80) | 26.4 | 8.0 | 0.20 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.9783 | 0.9715 | 0.9901 | 0.9893 | 0.9893 (80) | 26.4 | 8.4 | 0.21 | 1.9 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.9792 | 0.9727 | 0.9905 | 0.9870 | 0.9886 (55) | 26.4 | 8.2 | 0.22 | 2.0 |
| pspnet | pspnet | none | 0.9790 | 0.9725 | 0.9904 | 0.9877 | 0.9877 (80) | 46.6 | 7.6 | 0.41 | 3.5 |
| pspnet_rep_none | pspnet | rep-none | 0.9776 | 0.9706 | 0.9898 | 0.9864 | 0.9869 (75) | 26.7 | 6.5 | 0.22 | 2.7 |
| pspnet_rep_mha | pspnet | rep-mha | 0.9802 | 0.9740 | 0.9910 | 0.9899 | 0.9899 (80) | 28.8 | 7.5 | 0.26 | 3.0 |
| pspnet_rep_cla | pspnet | rep-cla | 0.9785 | 0.9718 | 0.9902 | 0.9890 | 0.9890 (80) | 28.8 | 8.1 | 0.27 | 3.3 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.1543 | - | 0.7859 | 0.1561 | 0.1561 (100) | 31.0 | 4.1 | 0.18 | 4.5 |
| unet_rep_none_lv1 | unet | rep-none | 0.1694 | - | 0.7816 | 0.1664 | 0.1664 (100) | 25.8 | 4.1 | 0.18 | 4.5 |
| unet_rep_mha_lv1 | unet | rep-mha | 0.1172 | - | 0.7575 | 0.1023 | 0.1044 (95) | 34.2 | 5.1 | 0.19 | 4.7 |
| unet_rep_mhla_lv1 | unet | rep-mhla | 0.1365 | - | 0.7711 | 0.1337 | 0.1337 (100) | 34.2 | 5.6 | 0.19 | 4.9 |
| unet_rep_cla_lv1 | unet | rep-cla | 0.1478 | - | 0.7752 | 0.1533 | 0.1533 (100) | 34.2 | 5.9 | 0.19 | 4.9 |
| unet_rep_kvt_lv1 | unet | rep-kvt-top64 | 0.1020 | - | 0.7538 | 0.0942 | 0.0946 (95) | 34.2 | 5.5 | 0.20 | 4.9 |
| unet_rep_convnn_lv1 | unet | rep-convnn-k9-depthwise | 0.0947 | - | 0.7501 | 0.0902 | 0.0902 (100) | 34.2 | 5.9 | 0.27 | 5.2 |
| unet_rep_convnn_sampled_lv1 | unet | rep-convnn-sampled-k9-depthwise-random64 | 0.1053 | - | 0.7543 | 0.1021 | 0.1023 (90) | 34.2 | 6.3 | 0.26 | 5.4 |
| unet_rep_none_lv2 | unet | rep-none-lv2 | 0.1336 | - | 0.7664 | 0.1408 | 0.1408 (100) | 20.0 | 4.4 | 0.18 | 4.9 |
| unet_rep_mha_lv2 | unet | rep-mha-lv2 | 0.1224 | - | 0.7589 | 0.1204 | 0.1204 (100) | 32.7 | 7.4 | 0.22 | 5.7 |
| unet_rep_mhla_lv2 | unet | rep-mhla-lv2 | 0.1344 | - | 0.7648 | 0.1352 | 0.1375 (95) | 32.7 | 8.8 | 0.23 | 6.3 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.1291 | - | 0.7664 | 0.1291 | 0.1291 (100) | 32.7 | 9.1 | 0.23 | 6.4 |
| unet_rep_kvt_lv2 | unet | rep-kvt-top64-lv2 | 0.1353 | - | 0.7644 | 0.1277 | 0.1277 (100) | 32.7 | 9.4 | 0.36 | 9.3 |
| unet_rep_convnn_lv2 | unet | rep-convnn-k9-depthwise-lv2 | 0.1020 | - | 0.7530 | 0.0988 | 0.0988 (100) | 32.6 | 8.8 | 0.91 | 7.8 |
| unet_rep_none_lv3 | unet | rep-none-lv3 | 0.0767 | - | 0.7468 | 0.0765 | 0.0766 (95) | 18.6 | 4.9 | 0.19 | 5.8 |
| unet_rep_mha_lv3 | unet | rep-mha-lv3 | 0.1591 | - | 0.7612 | 0.1459 | 0.1459 (100) | 32.3 | 10.7 | 0.34 | 7.7 |
| unet_rep_mhla_lv3 | unet | rep-mhla-lv3 | 0.1740 | - | 0.7630 | 0.1517 | 0.1517 (100) | 32.3 | 12.1 | 0.31 | 9.2 |
| unet_rep_cla_lv3 | unet | rep-cla-lv3 | 0.1672 | - | 0.7636 | 0.1578 | 0.1609 (80) | 32.3 | 12.7 | 0.33 | 9.4 |
| unet_rep_none_lv5 | unet | rep-none-lv5 | 0.0403 | - | 0.7344 | 0.0398 | 0.0400 (80) | 18.2 | 6.2 | 0.29 | 10.4 |
| unet_rep_mhla_lv5 | unet | rep-mhla-lv5 | 0.1006 | - | 0.7181 | 0.0975 | 0.0990 (85) | 32.2 | 29.2 | 0.81 | 26.1 |
| unet_rep_cla_lv5 | unet | rep-cla-lv5 | 0.0920 | - | 0.7169 | 0.0915 | 0.0946 (85) | 32.2 | 26.8 | 0.88 | 27.0 |
| deeplabv3plus | deeplabv3plus | none | 0.7612 | - | 0.9449 | 0.7404 | 0.7513 (60) | 40.4 | 7.8 | 0.11 | 2.1 |
| deeplabv3plus_rep_none | deeplabv3plus | rep-none | 0.6915 | - | 0.9296 | 0.6632 | 0.6718 (45) | 25.9 | 7.0 | 0.10 | 1.9 |
| deeplabv3plus_rep_mha | deeplabv3plus | rep-mha | 0.7549 | - | 0.9438 | 0.7451 | 0.7521 (95) | 26.4 | 8.2 | 0.11 | 1.9 |
| deeplabv3plus_rep_cla | deeplabv3plus | rep-cla | 0.7542 | - | 0.9432 | 0.7288 | 0.7357 (55) | 26.4 | 8.7 | 0.11 | 2.0 |
| deeplabv3plus_rep_convnn | deeplabv3plus | rep-convnn-k9-depthwise | 0.7524 | - | 0.9423 | 0.7380 | 0.7455 (70) | 26.4 | 8.4 | 0.11 | 2.0 |
| pspnet | pspnet | none | 0.7355 | - | 0.9402 | 0.6970 | 0.7054 (50) | 46.6 | 7.7 | 0.21 | 3.5 |
| pspnet_rep_none | pspnet | rep-none | 0.6767 | - | 0.9264 | 0.6471 | 0.6512 (55) | 26.7 | 6.7 | 0.12 | 2.9 |
| pspnet_rep_mha | pspnet | rep-mha | 0.7521 | - | 0.9436 | 0.7317 | 0.7398 (85) | 28.8 | 7.5 | 0.14 | 3.2 |
| pspnet_rep_cla | pspnet | rep-cla | 0.7515 | - | 0.9431 | 0.7388 | 0.7436 (60) | 28.8 | 8.3 | 0.14 | 3.4 |

## 03_attention_insert: Attention added after the convolutions (--attn-mode insert)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9265 | 0.8728 | 0.9825 | 0.9216 | 0.9216 (50) | 31.0 | 3.9 | 0.35 | 4.4 |
| unet_mha | unet | mha | 0.9278 | 0.8751 | 0.9828 | 0.9176 | 0.9176 (50) | 43.7 | 4.4 | 0.38 | 4.7 |
| unet_mhla | unet | mhla | 0.9340 | 0.8857 | 0.9844 | 0.9311 | 0.9324 (45) | 43.7 | 4.7 | 0.38 | 4.8 |
| unet_cla | unet | cla | 0.9343 | 0.8863 | 0.9845 | 0.9314 | 0.9314 (50) | 43.7 | 4.7 | 0.38 | 4.8 |
| unet_kvt | unet | kvt-top64 | 0.9283 | 0.8760 | 0.9830 | 0.9221 | 0.9221 (50) | 43.7 | 4.8 | 0.39 | 4.8 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9262 | 0.8724 | 0.9825 | 0.9216 | 0.9216 (50) | 43.7 | 4.8 | 0.43 | 4.9 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9251 | 0.8704 | 0.9822 | 0.9189 | 0.9189 (50) | 43.7 | 5.1 | 0.44 | 5.1 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9288 | 0.8769 | 0.9831 | 0.9180 | 0.9180 (50) | 47.6 | 6.8 | 0.49 | 5.9 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9335 | 0.8849 | 0.9843 | 0.9306 | 0.9306 (50) | 47.6 | 7.2 | 0.48 | 6.3 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9335 | 0.8848 | 0.9843 | 0.9309 | 0.9309 (50) | 47.6 | 7.4 | 0.48 | 6.4 |
| deeplabv3plus | deeplabv3plus | none | 0.9517 | 0.9161 | 0.9888 | 0.9511 | 0.9511 (50) | 40.3 | 7.7 | 0.21 | 2.1 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9516 | 0.9159 | 0.9889 | 0.9527 | 0.9530 (45) | 41.1 | 8.1 | 0.22 | 2.1 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9517 | 0.9161 | 0.9889 | 0.9525 | 0.9525 (50) | 41.1 | 8.2 | 0.22 | 2.1 |
| pspnet | pspnet | none | 0.9475 | 0.9089 | 0.9878 | 0.9476 | 0.9476 (50) | 46.6 | 7.7 | 0.42 | 3.5 |
| pspnet_mha | pspnet | mha | 0.9482 | 0.9101 | 0.9880 | 0.9492 | 0.9492 (50) | 49.8 | 8.3 | 0.46 | 3.5 |
| pspnet_cla | pspnet | cla | 0.9480 | 0.9097 | 0.9879 | 0.9484 | 0.9484 (50) | 49.8 | 8.3 | 0.46 | 3.5 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9281 | 0.8756 | 0.9829 | 0.9226 | 0.9226 (50) | 43.7 | 4.9 | 0.44 | 4.7 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.9426 | 0.9252 | 0.9732 | 0.9489 | 0.9497 (75) | 31.0 | 4.0 | 0.34 | 4.4 |
| unet_mha | unet | mha | 0.9459 | 0.9296 | 0.9748 | 0.9533 | 0.9533 (80) | 43.7 | 4.5 | 0.38 | 4.7 |
| unet_mhla | unet | mhla | 0.9532 | 0.9388 | 0.9783 | 0.9603 | 0.9603 (80) | 43.7 | 4.9 | 0.38 | 4.8 |
| unet_cla | unet | cla | 0.9521 | 0.9375 | 0.9778 | 0.9636 | 0.9636 (80) | 43.7 | 4.9 | 0.38 | 4.8 |
| unet_kvt | unet | kvt-top64 | 0.9434 | 0.9264 | 0.9736 | 0.9508 | 0.9516 (75) | 43.7 | 4.9 | 0.39 | 4.8 |
| unet_convnn | unet | convnn-k9-depthwise | 0.9419 | 0.9245 | 0.9729 | 0.9503 | 0.9503 (80) | 43.7 | 4.9 | 0.43 | 4.9 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.9433 | 0.9262 | 0.9736 | 0.9470 | 0.9470 (80) | 43.7 | 5.1 | 0.43 | 5.1 |
| unet_mha_lv3 | unet | mha-lv3 | 0.9491 | 0.9336 | 0.9764 | 0.9607 | 0.9609 (75) | 47.6 | 6.9 | 0.48 | 5.9 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.9552 | 0.9415 | 0.9793 | 0.9634 | 0.9634 (80) | 47.6 | 7.2 | 0.47 | 6.3 |
| unet_cla_lv3 | unet | cla-lv3 | 0.9532 | 0.9388 | 0.9783 | 0.9638 | 0.9638 (80) | 47.6 | 7.5 | 0.48 | 6.4 |
| deeplabv3plus | deeplabv3plus | none | 0.9789 | 0.9723 | 0.9904 | 0.9876 | 0.9877 (75) | 40.3 | 7.7 | 0.21 | 2.1 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.9780 | 0.9711 | 0.9899 | 0.9876 | 0.9888 (40) | 41.1 | 8.0 | 0.22 | 2.1 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.9773 | 0.9703 | 0.9897 | 0.9875 | 0.9880 (55) | 41.1 | 8.3 | 0.22 | 2.1 |
| pspnet | pspnet | none | 0.9790 | 0.9725 | 0.9904 | 0.9877 | 0.9877 (80) | 46.6 | 7.6 | 0.41 | 3.5 |
| pspnet_mha | pspnet | mha | 0.9792 | 0.9728 | 0.9905 | 0.9878 | 0.9882 (75) | 49.8 | 8.4 | 0.45 | 3.5 |
| pspnet_cla | pspnet | cla | 0.9793 | 0.9728 | 0.9906 | 0.9887 | 0.9887 (70) | 49.8 | 8.3 | 0.45 | 3.5 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.9409 | 0.9231 | 0.9724 | 0.9497 | 0.9497 (80) | 43.7 | 5.0 | 0.43 | 4.7 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | unet | none | 0.1543 | - | 0.7859 | 0.1561 | 0.1561 (100) | 31.0 | 4.1 | 0.18 | 4.5 |
| unet_mha | unet | mha | 0.1235 | - | 0.7727 | 0.1086 | 0.1086 (100) | 43.7 | 4.7 | 0.19 | 4.7 |
| unet_mhla | unet | mhla | 0.1730 | - | 0.7890 | 0.1649 | 0.1649 (100) | 43.7 | 5.0 | 0.19 | 4.8 |
| unet_cla | unet | cla | 0.1564 | - | 0.7840 | 0.1412 | 0.1412 (100) | 43.7 | 5.1 | 0.19 | 4.8 |
| unet_kvt | unet | kvt-top64 | 0.1426 | - | 0.7681 | 0.1541 | 0.1541 (100) | 43.7 | 5.2 | 0.20 | 4.8 |
| unet_convnn | unet | convnn-k9-depthwise | 0.1336 | - | 0.7678 | 0.1443 | 0.1443 (100) | 43.7 | 5.2 | 0.22 | 5.0 |
| unet_convnn_sampled | unet | convnn-sampled-k9-depthwise-random64 | 0.1334 | - | 0.7685 | 0.1300 | 0.1300 (100) | 43.7 | 5.6 | 0.22 | 5.1 |
| unet_mha_lv3 | unet | mha-lv3 | 0.1843 | - | 0.7817 | 0.1641 | 0.1778 (75) | 47.6 | 7.0 | 0.25 | 5.9 |
| unet_mhla_lv3 | unet | mhla-lv3 | 0.2048 | - | 0.7856 | 0.1652 | 0.1834 (95) | 47.6 | 7.4 | 0.24 | 6.3 |
| unet_cla_lv3 | unet | cla-lv3 | 0.1984 | - | 0.7862 | 0.1742 | 0.1808 (90) | 47.6 | 7.7 | 0.24 | 6.4 |
| deeplabv3plus | deeplabv3plus | none | 0.7612 | - | 0.9449 | 0.7404 | 0.7513 (60) | 40.4 | 7.8 | 0.11 | 2.1 |
| deeplabv3plus_mha | deeplabv3plus | mha | 0.7472 | - | 0.9411 | 0.7626 | 0.7626 (100) | 41.2 | 8.3 | 0.11 | 2.2 |
| deeplabv3plus_cla | deeplabv3plus | cla | 0.7532 | - | 0.9412 | 0.7466 | 0.7488 (90) | 41.2 | 8.5 | 0.12 | 2.2 |
| pspnet | pspnet | none | 0.7355 | - | 0.9402 | 0.6970 | 0.7054 (50) | 46.6 | 7.7 | 0.21 | 3.5 |
| pspnet_mha | pspnet | mha | 0.7548 | - | 0.9442 | 0.7204 | 0.7218 (85) | 49.8 | 8.4 | 0.23 | 3.5 |
| pspnet_cla | pspnet | cla | 0.7499 | - | 0.9426 | 0.7020 | 0.7127 (85) | 49.8 | 8.6 | 0.23 | 3.6 |
| unet_convnn_fast | unet | convnn-fast-k9-depthwise | 0.1279 | - | 0.7746 | 0.1255 | 0.1255 (100) | 43.7 | 5.6 | 0.23 | 4.7 |

## 04_segformer: SegFormer B0 / B1 / B2 with interchangeable attention

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_mha | segformer-b0 | mha | 0.8547 | 0.7514 | 0.9627 | 0.8535 | 0.8535 (50) | 4.1 | 7.2 | 0.19 | 1.0 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.8927 | 0.8150 | 0.9738 | 0.8893 | 0.8893 (50) | 3.2 | 8.7 | 0.22 | 1.2 |
| segformer_b0_cla | segformer-b0 | cla | 0.8835 | 0.7998 | 0.9710 | 0.8815 | 0.8815 (50) | 3.2 | 9.3 | 0.23 | 1.2 |
| segformer_b1_mha | segformer-b1 | mha | 0.7476 | 0.5755 | 0.9277 | 0.7387 | 0.7387 (50) | 15.1 | 7.3 | 0.19 | 1.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9098 | 0.8444 | 0.9782 | 0.9051 | 0.9051 (50) | 11.8 | 8.8 | 0.22 | 1.8 |
| segformer_b1_cla | segformer-b1 | cla | 0.9012 | 0.8296 | 0.9759 | 0.8993 | 0.8993 (50) | 11.8 | 9.2 | 0.23 | 1.8 |
| segformer_b2_mha | segformer-b2 | mha | 0.7517 | 0.5829 | 0.9285 | 0.7429 | 0.7429 (50) | 27.6 | 12.6 | 0.31 | 2.4 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9163 | 0.8554 | 0.9799 | 0.9106 | 0.9106 (50) | 20.4 | 15.9 | 0.37 | 2.8 |
| segformer_b2_cla | segformer-b2 | cla | 0.9107 | 0.8459 | 0.9784 | 0.9087 | 0.9111 (45) | 20.4 | 16.8 | 0.39 | 2.9 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.8989 | 0.8257 | 0.9753 | 0.8915 | 0.8915 (50) | 3.2 | 8.4 | 0.41 | 6.2 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.8986 | 0.8252 | 0.9753 | 0.8899 | 0.8899 (50) | 3.2 | 8.8 | 0.46 | 1.5 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_mha | segformer-b0 | mha | 0.8354 | 0.7934 | 0.9167 | 0.8443 | 0.8443 (80) | 4.1 | 7.2 | 0.19 | 1.0 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.9206 | 0.8971 | 0.9624 | 0.9325 | 0.9325 (80) | 3.2 | 8.7 | 0.22 | 1.2 |
| segformer_b0_cla | segformer-b0 | cla | 0.8991 | 0.8702 | 0.9514 | 0.9025 | 0.9025 (80) | 3.2 | 9.4 | 0.23 | 1.2 |
| segformer_b1_mha | segformer-b1 | mha | 0.7958 | 0.7476 | 0.8933 | 0.7947 | 0.7968 (60) | 15.1 | 7.3 | 0.19 | 1.6 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.9394 | 0.9210 | 0.9717 | 0.9418 | 0.9418 (80) | 11.8 | 8.8 | 0.22 | 1.8 |
| segformer_b1_cla | segformer-b1 | cla | 0.9175 | 0.8935 | 0.9607 | 0.9206 | 0.9208 (70) | 11.8 | 9.3 | 0.23 | 1.8 |
| segformer_b2_mha | segformer-b2 | mha | 0.8212 | 0.7761 | 0.9087 | 0.8238 | 0.8238 (80) | 27.6 | 12.7 | 0.30 | 2.4 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.9442 | 0.9273 | 0.9740 | 0.9523 | 0.9523 (80) | 20.4 | 15.6 | 0.36 | 2.8 |
| segformer_b2_cla | segformer-b2 | cla | 0.9281 | 0.9067 | 0.9662 | 0.9380 | 0.9380 (80) | 20.4 | 17.0 | 0.39 | 2.9 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.9256 | 0.9036 | 0.9648 | 0.9386 | 0.9386 (80) | 3.2 | 8.3 | 0.40 | 6.2 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.9202 | 0.8967 | 0.9622 | 0.9351 | 0.9367 (75) | 3.2 | 8.9 | 0.40 | 1.5 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_mha | segformer-b0 | mha | 0.1036 | - | 0.7315 | 0.0901 | 0.0901 (100) | 4.1 | 7.3 | 0.10 | 1.1 |
| segformer_b0_mhla | segformer-b0 | mhla | 0.2165 | - | 0.7617 | 0.1872 | 0.1966 (85) | 3.3 | 9.1 | 0.12 | 1.3 |
| segformer_b0_cla | segformer-b0 | cla | 0.1575 | - | 0.7445 | 0.1407 | 0.1407 (100) | 3.3 | 9.7 | 0.12 | 1.3 |
| segformer_b1_mha | segformer-b1 | mha | 0.0473 | - | 0.7351 | 0.0423 | 0.0426 (95) | 15.1 | 7.3 | 0.10 | 1.7 |
| segformer_b1_mhla | segformer-b1 | mhla | 0.2282 | - | 0.7697 | 0.2245 | 0.2281 (85) | 11.8 | 9.1 | 0.11 | 2.0 |
| segformer_b1_cla | segformer-b1 | cla | 0.1725 | - | 0.7378 | 0.1767 | 0.1851 (75) | 11.8 | 9.4 | 0.12 | 2.0 |
| segformer_b2_mha | segformer-b2 | mha | 0.0528 | - | 0.7353 | 0.0504 | 0.0538 (90) | 27.6 | 12.5 | 0.16 | 2.5 |
| segformer_b2_mhla | segformer-b2 | mhla | 0.2368 | - | 0.7726 | 0.2302 | 0.2389 (95) | 20.4 | 16.2 | 0.19 | 3.0 |
| segformer_b2_cla | segformer-b2 | cla | 0.1912 | - | 0.7472 | 0.1963 | 0.1989 (75) | 20.4 | 16.9 | 0.20 | 3.0 |
| segformer_b0_kvt | segformer-b0 | kvt-top64 | 0.1967 | - | 0.7505 | 0.1683 | 0.1772 (85) | 3.3 | 8.8 | 0.21 | 6.3 |
| segformer_b0_convnn | segformer-b0 | convnn-k9-depthwise | 0.1927 | - | 0.7503 | 0.1682 | 0.1758 (90) | 3.2 | 9.2 | 0.23 | 1.6 |

## 05_cla_ablations: CLA ablations (SegFormer-B1 and U-Net with CLA stages)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_cla | segformer-b1 | cla | 0.9012 | 0.8296 | 0.9759 | 0.8993 | 0.8993 (50) | 11.8 | 9.2 | 0.23 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9045 | 0.8354 | 0.9768 | 0.9017 | 0.9021 (40) | 11.8 | 9.1 | 0.23 | 1.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9051 | 0.8363 | 0.9770 | 0.8984 | 0.8984 (50) | 11.8 | 9.7 | 0.24 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9001 | 0.8278 | 0.9756 | 0.8992 | 0.8992 (50) | 11.8 | 11.3 | 0.28 | 2.2 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.8985 | 0.8252 | 0.9751 | 0.8943 | 0.8943 (50) | 11.8 | 12.0 | 0.27 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.8995 | 0.8268 | 0.9755 | 0.8995 | 0.8995 (50) | 11.8 | 12.1 | 0.27 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.8987 | 0.8254 | 0.9753 | 0.8958 | 0.8958 (50) | 11.8 | 10.1 | 0.25 | 1.9 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.8972 | 0.8229 | 0.9749 | 0.8980 | 0.8980 (50) | 11.8 | 12.7 | 0.29 | 2.0 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9023 | 0.8316 | 0.9762 | 0.9005 | 0.9005 (50) | 16.4 | 9.7 | 0.23 | 1.8 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9018 | 0.8307 | 0.9761 | 0.8976 | 0.8976 (50) | 11.8 | 9.7 | 0.23 | 1.9 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9050 | 0.8360 | 0.9770 | 0.8974 | 0.8974 (50) | 32.7 | 8.9 | 0.46 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9067 | 0.8389 | 0.9775 | 0.8996 | 0.8996 (50) | 32.7 | 8.9 | 0.46 | 6.3 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9062 | 0.8382 | 0.9773 | 0.9016 | 0.9016 (50) | 32.7 | 9.3 | 0.49 | 6.3 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9066 | 0.8388 | 0.9774 | 0.8963 | 0.8963 (50) | 32.7 | 11.0 | 0.49 | 6.4 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9293 | 0.8777 | 0.9833 | 0.9222 | 0.9228 (45) | 32.7 | 9.5 | 0.48 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9252 | 0.8706 | 0.9822 | 0.9228 | 0.9253 (45) | 32.7 | 11.5 | 0.50 | 6.6 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9047 | 0.8355 | 0.9769 | 0.8928 | 0.8928 (50) | 32.7 | 8.9 | 0.47 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9045 | 0.8352 | 0.9769 | 0.8958 | 0.8958 (50) | 20.0 | 6.3 | 0.39 | 5.3 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_cla | segformer-b1 | cla | 0.9175 | 0.8935 | 0.9607 | 0.9206 | 0.9208 (70) | 11.8 | 9.3 | 0.23 | 1.8 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.9162 | 0.8917 | 0.9601 | 0.9200 | 0.9200 (80) | 11.8 | 9.3 | 0.23 | 1.8 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.9214 | 0.8984 | 0.9627 | 0.9284 | 0.9334 (75) | 11.8 | 9.8 | 0.24 | 1.8 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.9140 | 0.8890 | 0.9590 | 0.9236 | 0.9245 (70) | 11.8 | 11.6 | 0.28 | 2.2 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.9054 | 0.8784 | 0.9545 | 0.9106 | 0.9114 (70) | 11.8 | 12.1 | 0.27 | 1.9 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.9021 | 0.8746 | 0.9528 | 0.9139 | 0.9160 (70) | 11.8 | 12.1 | 0.27 | 2.1 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.9236 | 0.9011 | 0.9639 | 0.9315 | 0.9315 (80) | 11.8 | 9.9 | 0.24 | 1.9 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.9184 | 0.8945 | 0.9613 | 0.9222 | 0.9258 (75) | 11.8 | 12.6 | 0.28 | 2.0 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.9235 | 0.9009 | 0.9639 | 0.9319 | 0.9325 (75) | 16.4 | 9.9 | 0.23 | 1.8 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.9176 | 0.8936 | 0.9608 | 0.9179 | 0.9231 (70) | 11.8 | 9.8 | 0.23 | 1.9 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.9326 | 0.9124 | 0.9683 | 0.9404 | 0.9404 (80) | 32.7 | 9.0 | 0.46 | 6.3 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.9292 | 0.9082 | 0.9667 | 0.9384 | 0.9384 (80) | 32.7 | 8.8 | 0.46 | 6.3 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.9304 | 0.9096 | 0.9673 | 0.9394 | 0.9394 (80) | 32.7 | 9.2 | 0.49 | 6.3 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.9358 | 0.9165 | 0.9699 | 0.9435 | 0.9435 (80) | 32.7 | 11.2 | 0.48 | 6.4 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.9471 | 0.9310 | 0.9754 | 0.9546 | 0.9546 (80) | 32.7 | 9.5 | 0.48 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.9463 | 0.9301 | 0.9750 | 0.9519 | 0.9519 (65) | 32.7 | 11.5 | 0.50 | 6.6 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.9305 | 0.9098 | 0.9673 | 0.9445 | 0.9445 (80) | 32.7 | 9.1 | 0.46 | 6.3 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.9320 | 0.9116 | 0.9681 | 0.9437 | 0.9437 (80) | 20.0 | 6.3 | 0.39 | 5.3 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b1_cla | segformer-b1 | cla | 0.1725 | - | 0.7378 | 0.1767 | 0.1851 (75) | 11.8 | 9.4 | 0.12 | 2.0 |
| segformer_b1_cla_relu | segformer-b1 | cla-relu | 0.1810 | - | 0.7421 | 0.1864 | 0.1864 (100) | 11.8 | 9.6 | 0.12 | 1.9 |
| segformer_b1_cla_softmax | segformer-b1 | cla-softmax | 0.1731 | - | 0.7450 | 0.1683 | 0.1683 (100) | 11.8 | 10.2 | 0.12 | 2.0 |
| segformer_b1_cla_focused | segformer-b1 | cla-focused | 0.1608 | - | 0.7416 | 0.1612 | 0.1612 (100) | 11.8 | 11.8 | 0.14 | 2.4 |
| segformer_b1_cla_blk2 | segformer-b1 | cla-blk2 | 0.1788 | - | 0.7476 | 0.1962 | 0.1962 (100) | 11.8 | 12.3 | 0.14 | 2.1 |
| segformer_b1_cla_blk4 | segformer-b1 | cla-blk4 | 0.1796 | - | 0.7439 | 0.2136 | 0.2168 (85) | 11.8 | 12.3 | 0.14 | 2.2 |
| segformer_b1_cla_loc3 | segformer-b1 | cla-loc3 | 0.2155 | - | 0.7683 | 0.2258 | 0.2321 (95) | 11.8 | 10.4 | 0.13 | 2.1 |
| segformer_b1_cla_blk2_loc3 | segformer-b1 | cla-blk2-loc3 | 0.2216 | - | 0.7662 | 0.2423 | 0.2423 (100) | 11.8 | 13.1 | 0.15 | 2.1 |
| segformer_b1_cla_kv2 | segformer-b1 | cla-kv2 | 0.1660 | - | 0.7415 | 0.1648 | 0.1648 (100) | 16.4 | 10.2 | 0.12 | 1.9 |
| segformer_b1_cla_convbackend | segformer-b1 | cla-convbk | 0.1745 | - | 0.7391 | 0.1702 | 0.1702 (100) | 11.8 | 10.2 | 0.12 | 2.0 |
| unet_rep_cla_lv2 | unet | rep-cla-lv2 | 0.1291 | - | 0.7664 | 0.1291 | 0.1291 (100) | 32.7 | 9.1 | 0.23 | 6.4 |
| unet_rep_cla_lv2_relu | unet | rep-cla-relu-lv2 | 0.1441 | - | 0.7721 | 0.1491 | 0.1491 (100) | 32.7 | 9.2 | 0.23 | 6.4 |
| unet_rep_cla_lv2_softmax | unet | rep-cla-softmax-lv2 | 0.1330 | - | 0.7673 | 0.1201 | 0.1243 (90) | 32.7 | 9.6 | 0.25 | 6.4 |
| unet_rep_cla_lv2_blk2 | unet | rep-cla-blk2-lv2 | 0.1261 | - | 0.7613 | 0.1185 | 0.1185 (100) | 32.7 | 11.4 | 0.25 | 6.5 |
| unet_rep_cla_lv2_loc3 | unet | rep-cla-loc3-lv2 | 0.1638 | - | 0.7728 | 0.1519 | 0.1630 (90) | 32.7 | 9.7 | 0.24 | 6.5 |
| unet_rep_cla_lv2_blk2_loc3 | unet | rep-cla-blk2-loc3-lv2 | 0.1502 | - | 0.7751 | 0.1609 | 0.1664 (95) | 32.7 | 11.9 | 0.25 | 6.6 |
| unet_rep_cla_lv2_hd32 | unet | rep-cla-hd32-lv2 | 0.1274 | - | 0.7655 | 0.1148 | 0.1184 (95) | 32.7 | 9.1 | 0.24 | 6.4 |
| unet_rep_cla_lv2_d1 | unet | rep-cla-d1-lv2 | 0.1746 | - | 0.7764 | 0.1610 | 0.1610 (100) | 20.0 | 6.4 | 0.20 | 5.3 |

## 06_resolution: 512 px training (batch 8)

### CUB-200-2011

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet_512 | unet | none | 0.9052 | 0.8364 | 0.9770 | 0.8954 | 0.8954 (50) | 31.0 | 9.0 | 1.34 | 12.1 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.8843 | 0.8005 | 0.9717 | 0.8791 | 0.8791 (50) | 32.3 | 71.3 | 3.89 | 18.5 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8558 | 0.7526 | 0.9636 | 0.8484 | 0.8484 (50) | 32.3 | 28.9 | 2.46 | 21.8 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7372 | 0.5581 | 0.9243 | 0.7321 | 0.7321 (50) | 32.2 | 101.4 | 10.87 | 14.5 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.7642 | 0.6052 | 0.9313 | 0.7668 | 0.7668 (50) | 15.1 | 7.3 | 0.49 | 2.9 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9282 | 0.8758 | 0.9829 | 0.9260 | 0.9260 (50) | 11.8 | 9.1 | 0.56 | 3.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9236 | 0.8679 | 0.9818 | 0.9189 | 0.9189 (50) | 11.8 | 9.8 | 0.58 | 3.5 |

### Oxford-IIIT Pet

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet_512 | unet | none | 0.9237 | 0.9010 | 0.9639 | 0.9343 | 0.9343 (80) | 31.0 | 9.4 | 1.32 | 12.1 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.9099 | 0.8831 | 0.9572 | 0.9183 | 0.9183 (80) | 32.3 | 71.4 | 3.83 | 18.5 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.8809 | 0.8468 | 0.9422 | 0.8917 | 0.8917 (80) | 32.3 | 28.9 | 2.43 | 21.8 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.7166 | 0.6498 | 0.8455 | 0.6975 | 0.6975 (80) | 32.2 | 101.4 | 10.69 | 14.5 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.6326 | 0.5699 | 0.7829 | 0.6242 | 0.6317 (70) | 15.1 | 7.4 | 0.49 | 2.9 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.9449 | 0.9283 | 0.9743 | 0.9561 | 0.9561 (80) | 11.8 | 9.3 | 0.55 | 3.4 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.9365 | 0.9174 | 0.9703 | 0.9442 | 0.9442 (80) | 11.8 | 9.9 | 0.57 | 3.5 |

### Pascal VOC 2012 (val)

| config | model | attention | mIoU | fg IoU | pix acc | val mIoU | best val (ep) | params (M) | ms/img | train h | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet_512 | unet | none | 0.1110 | - | 0.7726 | 0.1031 | 0.1031 (100) | 31.0 | 9.6 | 0.67 | 12.1 |
| unet_rep_mha_lv3_512 | unet | rep-mha-lv3 | 0.1083 | - | 0.7367 | 0.1242 | 0.1307 (95) | 32.3 | 71.6 | 1.91 | 18.6 |
| unet_rep_cla_lv3_512 | unet | rep-cla-lv3 | 0.1244 | - | 0.7434 | 0.1236 | 0.1236 (100) | 32.3 | 29.3 | 1.22 | 21.9 |
| unet_rep_cla_lv5_512 | unet | rep-cla-lv5 | 0.0851 | - | 0.7225 | 0.0762 | 0.0774 (80) | 32.2 | 101.6 | 5.32 | 14.6 |
| segformer_b1_mha_512 | segformer-b1 | mha | 0.0372 | - | 0.7346 | 0.0370 | 0.0392 (60) | 15.1 | 7.6 | 0.30 | 3.2 |
| segformer_b1_mhla_512 | segformer-b1 | mhla | 0.2815 | - | 0.7925 | 0.2750 | 0.2750 (100) | 11.8 | 9.5 | 0.29 | 3.7 |
| segformer_b1_cla_512 | segformer-b1 | cla | 0.2008 | - | 0.7499 | 0.1983 | 0.1983 (100) | 11.8 | 9.9 | 0.30 | 3.8 |
