#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -p vip_gpu_ailab
#SBATCH -A ai4neuro
#SBATCH --output=slurm_out/%j-slurm.out

module purge
module load compilers/gcc/11.3.0  compilers/cuda/12.4 cudnn/8.9.5.29_cuda12.x
export LD_PRELOAD=$LD_PRELOAD:/home/bingxing2/ailab/raojiyong/.conda/envs/biomni_e1/lib/libgomp.so.1
export LD_PRELOAD=$LD_PRELOAD:/home/bingxing2/ailab/raojiyong/.conda/envs/biomni_e1/lib/python3.11/site-packages/scikit_learn.libs/libgomp-947d5fa1.so.1.0.0
# export CUDA_HOME=/home/bingxing2/apps/compilers/cuda/cuda-12.4:$CUDA_HOME
# export LD_LIBRARY_PATH=/home/bingxing2/apps/compilers/cuda/cuda-12.4/lib64:$LD_LIBRARY_PATH
source /home/bingxing2/apps/miniforge3/24.1.2/etc/profile.d/conda.sh
conda activate biomni_e1

python test_v6_human_loop.py