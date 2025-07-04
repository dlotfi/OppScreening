#!/bin/bash

# This script clones the DINO-Reg repository and installs the necessary dependencies.

# 1. Define the directory for the repository
DEST_DIR="DINO-Reg"

# 2. Remove the directory if it already exists to ensure a fresh clone
if [ -d "$DEST_DIR" ]; then
    echo "DINO-Reg directory already exists. Removing it for a fresh clone."
    rm -rf "$DEST_DIR"
fi

# 3. Clone the DINO-Reg repository
echo "Cloning DINO-Reg repository..."
git clone https://github.com/RPIDIAL/DINO-Reg.git "$DEST_DIR"

# Check if the clone was successful
if [ ! -d "$DEST_DIR" ]; then
    echo "Failed to clone the repository. Please check the URL and your internet connection."
    exit 1
fi

# 4. Create a new conda environment
CONDA_ENV_NAME="dinov2"
if conda info --envs | grep -q -w "^$CONDA_ENV_NAME "; then
    echo "Conda environment '$CONDA_ENV_NAME' already exists. No new environment will be created."
    exit 0
fi
echo "Creating conda environment '$CONDA_ENV_NAME'..."
conda create --name "$CONDA_ENV_NAME" python=3.9 -y

# 5. Install dependencies into the new environment using a here-document
echo "Installing dependencies into the '$CONDA_ENV_NAME' environment..."
conda run -n "$CONDA_ENV_NAME" pip install -r /dev/stdin <<EOF
--extra-index-url https://download.pytorch.org/whl/cu117
torch==2.0.0
torchvision==0.15.0
omegaconf
torchmetrics==0.10.3
fvcore
iopath
xformers==0.0.18
submitit
--extra-index-url https://pypi.nvidia.com
cuml-cu11
nibabel
scikit-image
scikit-learn
einops
tensorboard
matplotlib
EOF

# Check if pip install was successful
if [ $? -eq 0 ]; then
    echo "Dependencies installed successfully."
    echo "To activate the environment, run: conda activate $CONDA_ENV_NAME"
else
    echo "Failed to install dependencies."
    exit 1
fi
