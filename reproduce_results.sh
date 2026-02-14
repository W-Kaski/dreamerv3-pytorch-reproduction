#!/bin/bash

# DreamerV3 Reproduction Script for DMC Walker Walk
# This script runs the baseline configuration that achieved ~860 eval_return.

# 1. Stop any existing containers to free up GPU memory
docker stop $(docker ps -q) 2>/dev/null

# 2. Run the baseline training
# Note: We include the WSL2 CUDA fix automatically
docker run --rm --gpus all \
  -v $PWD:/workspace \
  -v /usr/lib/wsl:/usr/lib/wsl \
  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
  dreamerv3-img \
  sh xvfb_run.sh python3 dreamer.py \
  --configs dmc_vision \
  --task dmc_walker_walk \
  --logdir ./logdir/dmc_walker_baseline \
  --steps 500000

echo "Training complete. Results are saved in ./logdir/dmc_walker_baseline"
echo "To visualize results, run: tensorboard --logdir ./logdir/dmc_walker_baseline"
