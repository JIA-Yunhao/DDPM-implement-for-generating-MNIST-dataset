# MNIST DDPM Report

## Setup
- Dataset: MNIST 28x28 grayscale, normalize to [-1, 1]
- Diffusion: linear beta schedule, T configurable in config.yaml
- Model: small time-conditioned U-Net

## Objective
Train a network to predict noise $\epsilon$ added at each step. The loss function is shown below:

$$
\mathcal{L} = \| \epsilon - \epsilon_\theta(x_t, t) \|^2
$$
Then infer an image from MNIST given noise sampled from gaussian distribution.
## Workflow
1. Forward noising: sample random noise and random time step t to get $x_t$ from $x_0$
2. Train $\epsilon_\theta$ on noise prediction
3. Reverse sampling: generate from noise to $x_0$

## Results

Trained for 200 epoch, diffusion step 100

- Forward noising grid: ![forward_grid_epoch_8](/home/y-jia/Desktop/forward_grid_epoch_8.png)

- Reverse denoising grid:

![reverse_grid_epoch_200](/home/y-jia/Desktop/reverse_grid_epoch_200.png)

- Generated digit grid: 

![step_100_samples_epoch_200](/home/y-jia/Desktop/step_100_samples_epoch_200.png)

- Loss curve: 

![image-20260516080710625](/home/y-jia/snap/typora/112/.config/Typora/typora-user-images/image-20260516080710625.png)



## Code

https://github.com/JIA-Yunhao/DDPM-implement-for-generating-MNIST-dataset/tree/master
