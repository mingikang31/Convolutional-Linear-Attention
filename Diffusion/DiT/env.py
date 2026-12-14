"""Load KEY=value lines from the repository's .env file into os.environ.

Used for HF_TOKEN: huggingface_hub reads it from the environment when downloading the VAE. Variables that are
already set in the shell take precedence over .env. The .env file is git-ignored; create it on each machine:

    echo 'HF_TOKEN=hf_...' > ~/Convolutional-Linear-Attention/.env
"""

import os
from pathlib import Path

_REPO = Path(os.environ.get("CLA_REPO", Path(__file__).resolve().parents[2]))


def load_env(path=_REPO / ".env"):
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)
