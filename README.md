# Reproduction of DreamerV3 on DMC

This project is a PyTorch reproduction of [Mastering Diverse Domains through World Models (DreamerV3)](https://arxiv.org/abs/2301.04104v1). It is optimized for running on **WSL2** with NVIDIA GPUs.

## 🚀 Quick Start (Reproduction)

To reproduce the **860+ eval_return** on `dmc_walker_walk`:
```bash
chmod +x reproduce_results.sh
./reproduce_results.sh
```

## 🛠 Dependencies

This project is designed to run inside a Docker container to avoid complex dependency issues.

- **Core**: PyTorch, MuJoCo 2.3.5, dm_control
- **Environment**: WSL2 (Ubuntu), NVIDIA Driver >= 535
- **Docker**: Requires `nvidia-container-toolkit` installed on host.

## 🏃 How to Run

### Baseline (Full DreamerV3)
Run the standard DMC Vision task:
```bash
docker run --rm --gpus all \
  -v $PWD:/workspace \
  -v /usr/lib/wsl:/usr/lib/wsl \
  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
  dreamerv3-img \
  sh xvfb_run.sh python3 dreamer.py \
  --configs dmc_vision --task dmc_walker_walk --logdir ./logdir/dmc_walker_baseline
```

### Ablation Study (No-Symlog)
Test the performance without Symlog compression (Reward/Value/Encoder):
```bash
docker run --rm --gpus all \
  -v $PWD:/workspace \
  -v /usr/lib/wsl:/usr/lib/wsl \
  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
  dreamerv3-img \
  sh xvfb_run.sh python3 dreamer.py \
  --configs dmc_vision ablation_no_symlog --task dmc_walker_walk --logdir ./logdir/ablation_no_symlog
```

## 📊 Visualization & Results

### 1. Real-time Monitoring (TensorBoard)
```bash
docker run -it --rm -v $PWD:/workspace -p 6006:6006 dreamerv3-img \
  tensorboard --logdir ./logdir --host 0.0.0.0
```

### 2. Comparison Plots
The `plots/` directory contains representative results from our experiments:
- `global_performance_compare.png`: Comparison of Eval Return across baseline and ablations.
- `kl_decomposition.png`: Visualization of KL components (dyn_loss, rep_loss).
- `symlog_ablation_impact.png`: Effect of removing Symlog on reward/model loss.

To generate new plots:
```bash
docker run -it --rm -v $PWD:/workspace dreamerv3-img \
  python3 plot_metrics.py --logdirs logdir/dmc_walker_baseline --keys returns --subplots
```

## 🧪 Ablation Studies
This repository includes pre-configured ablation profiles in `configs.yaml`:
1. **No-Symlog** (`ablation_no_symlog`): Disables symlog transformation on reward/value heads.
2. **KL Balancing V1** (`ablation_kl_v1`): Uses symmetric KL balancing ($1.0/1.0$ weights).

Our results confirm that **Symlog compression** is critical for stabilizing the reward head, and **Asymmetric KL Balancing** ($0.5/0.1$) prevents representation collapse.

## 📂 Project Structure
- `dreamer.py`: Main entry point.
- `models.py`: World Model and Actor-Critic logic.
- `networks.py`: RSSM, Encoder, and Decoder implementation.
- `configs.yaml`: Configuration profiles (includes ablation settings).
