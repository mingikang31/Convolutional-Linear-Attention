# Install repository
git clone https://github.com/mingikang31/Convolutional-Linear-Attention.git

# ImageNette2 dataset download
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz
tar -xzf imagenette2.tgz

rm -f ~/imagenette2.tgz

# Python env create
python3 -m venv ~/dit-venv --system-site-packages
source ~/dit-venv/bin/activate
python -m pip install --upgrade pip

pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu117
pip install --no-cache-dir timm diffusers accelerate gpustat

python -c "import torch, torchvision, timm, diffusers, accelerate; print('CUDA:', torch.cuda.is_available(), 'Torch:', torch.__version__)"
deactivate

# Eval env (FID/sFID/IS/Precision/Recall via DiT/evaluate_metrics.py, the ADM evaluator)
# Separate venv, no system site-packages: TensorFlow needs its own CUDA 12 libs (the [and-cuda] extra).
# Versions pinned to the ones that work on this node (Python 3.12.3, A100).
python3 -m venv ~/dit-eval-venv
source ~/dit-eval-venv/bin/activate
python -m pip install --upgrade pip

pip install --no-cache-dir "tensorflow[and-cuda]==2.22.0" scipy==1.18.1 requests==2.34.2 tqdm==4.70.1 pillow==13.0.0 gpustat

python -c "import tensorflow as tf, scipy, PIL, tqdm, requests; print('TF:', tf.__version__, 'GPUs:', tf.config.list_physical_devices('GPU'))"
deactivate

# Hugging Face token: train.py / sample.py / sample_ddp.py read it from the repo's .env (git-ignored, see DiT/env.py).
# Replace hf_... with your token; it is never committed:
echo 'HF_TOKEN=hf_...' > ~/Convolutional-Linear-Attention/.env