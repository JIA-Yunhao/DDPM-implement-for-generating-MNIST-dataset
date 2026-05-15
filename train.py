import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from diffusers import DDPMScheduler, UNet2DModel
import wandb

from utils import (
    ensure_dir,
    forward_noising_grid,
    load_config,
    plot_loss_curve,
    reverse_denoising_grid,
    save_image_grid,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config("config.yaml")

    set_seed(cfg["seed"])

    device = torch.device(
        "cuda" if cfg["device"] == "cuda" and torch.cuda.is_available() else "cpu"
    )

    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    dataset = datasets.MNIST(
        root="data", train=True, download=True, transform=tfm
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        drop_last=True,
    )

    model = UNet2DModel(
        sample_size=cfg["data"]["image_size"],
        in_channels=cfg["data"]["channels"],
        out_channels=cfg["data"]["channels"],
        layers_per_block=cfg["model"]["layers_per_block"],
        block_out_channels=[
            cfg["model"]["base_channels"] * m
            for m in cfg["model"]["channel_mults"]
        ],
        down_block_types=cfg["model"]["down_block_types"],
        up_block_types=cfg["model"]["up_block_types"],
        norm_num_groups=cfg["model"]["norm_num_groups"],
    ).to(device)

    scheduler = DDPMScheduler(
        num_train_timesteps=cfg["diffusion"]["T"],
        beta_start=cfg["diffusion"]["beta_start"],
        beta_end=cfg["diffusion"]["beta_end"],
        beta_schedule="linear",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    out_dir = cfg["outputs"]["out_dir"]
    ensure_dir(out_dir)

    losses = []
    global_step = 0
    use_wandb = args.wandb_project is not None or args.wandb_run is not None
    if use_wandb:
        wandb.init(
            project=args.wandb_project or "ddpm-mnist",
            name=args.wandb_run,
            config=cfg,
        )

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        for x0, _ in pbar:
            x0 = x0.to(device)
            t = torch.randint(
                0, scheduler.config.num_train_timesteps, (x0.size(0),), device=device
            )
            noise = torch.randn_like(x0)
            x_t = scheduler.add_noise(x0, noise, t)

            pred = model(x_t, t).sample
            loss = F.mse_loss(pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            global_step += 1
            if global_step % cfg["train"]["log_every"] == 0:
                pbar.set_postfix(loss=loss.item())
                if use_wandb:
                    wandb.log(
                        {"train/loss": loss.item(), "train/step": global_step},
                        step=global_step,
                    )

        if epoch % cfg["train"]["save_every"] == 0:
            model.eval()
            sample_shape = (
                cfg["outputs"]["sample_grid"],
                cfg["data"]["channels"],
                cfg["data"]["image_size"],
                cfg["data"]["image_size"],
            )
            with torch.no_grad():
                scheduler.set_timesteps(
                    scheduler.config.num_train_timesteps, device=device
                )
                x_t = torch.randn(sample_shape, device=device)
                for step_t in scheduler.timesteps:
                    model_out = model(x_t, step_t).sample
                    x_t = scheduler.step(model_out, step_t, x_t).prev_sample
                samples = x_t
            save_image_grid(
                samples,
                os.path.join(out_dir, f"samples_epoch_{epoch}.png"),
                nrow=int(cfg["outputs"]["sample_grid"] ** 0.5),
            )
            if use_wandb:
                wandb.log(
                    {
                        "samples": wandb.Image(
                            os.path.join(out_dir, f"samples_epoch_{epoch}.png")
                        ),
                        "epoch": epoch,
                    },
                    step=global_step,
                )

            if cfg["outputs"]["save_forward_grid"]:
                x0_vis = next(iter(loader))[0][:8].to(device)
                forward_grid = forward_noising_grid(
                    x0_vis, scheduler, steps=8, device=device
                )
                save_image_grid(
                    forward_grid,
                    os.path.join(out_dir, f"forward_grid_epoch_{epoch}.png"),
                    nrow=8,
                )
                if use_wandb:
                    wandb.log(
                        {
                            "forward_grid": wandb.Image(
                                os.path.join(
                                    out_dir, f"forward_grid_epoch_{epoch}.png"
                                )
                            )
                        },
                        step=global_step,
                    )

            if cfg["outputs"]["save_reverse_grid"]:
                reverse_grid = reverse_denoising_grid(
                    model,
                    scheduler,
                    shape=(1, 1, 28, 28),
                    steps=8,
                    device=device,
                )
                save_image_grid(
                    reverse_grid,
                    os.path.join(out_dir, f"reverse_grid_epoch_{epoch}.png"),
                    nrow=8,
                )
                if use_wandb:
                    wandb.log(
                        {
                            "reverse_grid": wandb.Image(
                                os.path.join(
                                    out_dir, f"reverse_grid_epoch_{epoch}.png"
                                )
                            )
                        },
                        step=global_step,
                    )

    if cfg["outputs"]["save_loss_curve"]:
        plot_loss_curve(losses, os.path.join(out_dir, "loss_curve.png"))
        if use_wandb:
            wandb.log(
                {"loss_curve": wandb.Image(os.path.join(out_dir, "loss_curve.png"))}
            )

    torch.save(model.state_dict(), os.path.join(out_dir, "ddpm_mnist.pt"))

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
