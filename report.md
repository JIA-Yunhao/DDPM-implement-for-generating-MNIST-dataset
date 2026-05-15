# MNIST DDPM Report

## Setup
- Dataset: MNIST 28x28 grayscale, normalize to [-1, 1]
- Diffusion: linear beta schedule, T configurable in config.yaml
- Model: small time-conditioned U-Net

## Objective
Train a network to predict noise $\epsilon$ added at each step.

$$
\mathcal{L} = \| \epsilon - \epsilon_\theta(x_t, t) \|^2
$$

## Workflow
1. Forward noising: sample $x_t$ from $x_0$
2. Train $\epsilon_\theta$ on noise prediction
3. Reverse sampling: generate from noise to $x_0$

## Results
- Forward noising grid: outputs/forward_grid_epoch_?.png
- Reverse denoising grid: outputs/reverse_grid_epoch_?.png
- Generated digit grid: outputs/samples_epoch_?.png
- Loss curve: outputs/loss_curve.png

## Notes
- Update T in config.yaml: diffusion.T = 100 or 200
- Record training time, device, and epochs here

## Code
- Main training: train.py
- Schedule: diffusion.py
- Model: model.py
- Utils: utils.py
- Config: config.yaml
