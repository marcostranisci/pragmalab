#!/bin/bash
#SBATCH --job-name=create_and_test
#SBATCH --output=create_and_test.out
#SBATCH --error=create_and_test.err
#SBATCH --cpus-per-task=10
#SBATCH --nodes=1
#SBATCH --nodelist=asus1
#SBATCH --time=08:30:00
#SBATCH --partition=asus1

set -e
set -x

echo "START: $(date)"
cd /temp
mkdir -p iner_MY_OWN_MINICONDA_MARCH26
mkdir -p iner_CACHE_MY_OWN_MINICONDA_MARCH26
mkdir -p iner_tmp
export CONDA_PKGS_DIRS=/temp/iner_CACHE_MY_OWN_MINICONDA_MARCH26
export TMPDIR=/temp/iner_tmp
export TMP_DIR=/temp/iner_tmp
export TMP=/temp/iner_tmp
export TEMP=/temp/iner_tmp
export PIP_CACHE_DIR=/temp/iner_CACHE_MY_OWN_MINICONDA_MARCH26



cd iner_MY_OWN_MINICONDA_MARCH26

wget https://repo.anaconda.com/miniconda/Miniconda3-py312_26.1.1-1-Linux-aarch64.sh

bash Miniconda3-py312_26.1.1-1-Linux-aarch64.sh -b -p /temp/iner_MY_OWN_MINICONDA_MARCH26/Miniconda3-py312_26.1.1-1-Linux-aarch64

echo "miniconda is installed"

source /temp/iner_MY_OWN_MINICONDA_MARCH26/Miniconda3-py312_26.1.1-1-Linux-aarch64/etc/profile.d/conda.sh

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -y -p /temp/iner_MY_OWN_MINICONDA_MARCH26/Miniconda3-py312_26.1.1-1-Linux-aarch64/envs/newpy_pip python=3.12

conda activate /temp/iner_MY_OWN_MINICONDA_MARCH26/Miniconda3-py312_26.1.1-1-Linux-aarch64/envs/newpy_pip

echo "pip installing"

pip install numpy scipy torch

echo "testing the environment"

python3 - << 'EOF'
import numpy as np
import torch
print("Numpy version:", np.__version__)
print("Torch version:", torch.__version__)
EOF

cd /temp
cp -r /home/iner/youfolder_project .
cd youfolder_project
python3 script.py
cp -r ./results.csv /home/iner/youfolder_project
cd /temp
echo "FINISH: $(date)"

echo "DONE"

cd ..
rm -rf youfolder_project
rm -rf iner_tmp
rm -rf iner_MY_OWN_MINICONDA_MARCH26
rm -rf iner_CACHE_MY_OWN_MINICONDA_MARCH26

