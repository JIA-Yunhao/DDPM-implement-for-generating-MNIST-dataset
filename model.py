import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb


class TimeEmbeddingMLP(nn.Module):
    def __init__(self, time_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t):
        return self.net(t)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, in_channels, base_channels, channel_mults, time_dim):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            TimeEmbeddingMLP(time_dim, time_dim),
        )

        chs = [base_channels * m for m in channel_mults]
        self.down1 = ConvBlock(in_channels, chs[0])
        self.down2 = ConvBlock(chs[0], chs[1])
        self.down3 = ConvBlock(chs[1], chs[2])
        self.pool = nn.MaxPool2d(2)

        self.up1 = nn.ConvTranspose2d(chs[2], chs[1], 2, stride=2)
        self.up_block1 = ConvBlock(chs[1] + chs[1], chs[1])
        self.up2 = nn.ConvTranspose2d(chs[1], chs[0], 2, stride=2)
        self.up_block2 = ConvBlock(chs[0] + chs[0], chs[0])

        self.out = nn.Conv2d(chs[0], in_channels, 1)
        self.time_proj = nn.Linear(time_dim, chs[2])

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        t_emb = self.time_proj(t_emb).view(-1, t_emb.size(1), 1, 1)

        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        d3 = d3 + t_emb

        u1 = self.up1(d3)
        u1 = torch.cat([u1, d2], dim=1)
        u1 = self.up_block1(u1)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, d1], dim=1)
        u2 = self.up_block2(u2)

        return self.out(u2)
