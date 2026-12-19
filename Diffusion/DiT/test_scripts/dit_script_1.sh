# Need to CD into DiT Repo folder
cd /home/exouser/Convolutional-Linear-Attention/Diffusion/DiT
RESULTS_DIR=./results_imagenette_300_epoch_256_size_256_batch_size

torchrun --nnodes=1 --nproc_per_node=1 --standalone train.py \
  --data-path /home/exouser/imagenette2/train \
  --results-dir $RESULTS_DIR \
  --model DiT-B/4 \
  --image-size 256 \
  --num-classes 10 \
  --epochs 150 \
  --global-batch-size 128 \
  --vae ema \
  --num-workers 4 \
  --log-every 10 \
  --ckpt-every 0
## [0] NVIDIA A100-SXM4-40GB | 52°C, 100 % | 35914 / 40960 MB | exouser(35904M)
### For batch size of 128, it takes 35.9GB of VRAM
  
python sample.py \
  --model DiT-B/4 \
  --vae ema \
  --image-size 256 \
  --num-classes 10 \
  --cfg-scale 4.0 \
  --num-sampling-steps 250 \
  --weights model \
  --seed 0 \
  --ckpt $RESULTS_DIR/000-DiT-B-4/checkpoints/final_save.pt \
  --save_dir $RESULTS_DIR/000-DiT-B-4/images