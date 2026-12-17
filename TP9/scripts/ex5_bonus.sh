#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -J tp9-ex5bonus
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh

for k in 1 2 3; do
    python -u zeroshot_chronos.py \
        --model-id autogluon/chronos-2-small \
        --fold "$k" \
        --context-length 2048
done
