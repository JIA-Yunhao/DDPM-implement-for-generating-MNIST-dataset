import os
import math
import yaml
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_image_grid(images, path, nrow):
    grid = make_grid(images, nrow=nrow, normalize=True, value_range=(-1, 1))
    plt.figure(figsize=(nrow, nrow))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_loss_curve(losses, path):
    plt.figure()
    plt.plot(losses)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def forward_noising_grid(x0, scheduler, steps, device):
    idx = torch.linspace(
        0, scheduler.config.num_train_timesteps - 1, steps, device=device
    ).long()
    noise = torch.randn_like(x0)
    images = []
    for t in idx:
        t_batch = torch.full((x0.size(0),), t, device=device, dtype=torch.long)
        x_t = scheduler.add_noise(x0, noise, t_batch)
        images.append(x_t)
    return torch.cat(images, dim=0)


def reverse_denoising_grid(model, scheduler, shape, steps, device):
    scheduler.set_timesteps(scheduler.config.num_train_timesteps, device=device)
    timesteps = scheduler.timesteps
    stride = max(len(timesteps) // (steps - 1), 1)
    with torch.no_grad():
        x_t = torch.randn(shape, device=device)
        images = [x_t]
        for i, t in enumerate(timesteps):
            model_out = model(x_t, t).sample
            x_t = scheduler.step(model_out, t, x_t).prev_sample
            if i % stride == 0 or i == len(timesteps) - 1:
                images.append(x_t)
        return torch.cat(images, dim=0)
