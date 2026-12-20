"""Dilated causal residual correction and variational context-modulated gating."""
import torch
from torch import nn
from torch.nn import functional as F

class CausalBlock(nn.Module):
    def __init__(self, input_channels, output_channels, kernel, dilation):
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.first = nn.Conv1d(input_channels, output_channels, kernel, padding=self.padding, dilation=dilation)
        self.second = nn.Conv1d(output_channels, output_channels, kernel, padding=self.padding, dilation=dilation)
        self.skip = nn.Conv1d(input_channels, output_channels, 1) if input_channels != output_channels else nn.Identity()

    def crop(self, x):
        return x[:, :, :-self.padding] if self.padding else x

    def forward(self, x):
        first = F.gelu(self.crop(self.first(x)))
        second = F.gelu(self.crop(self.second(first)))
        return second + self.skip(x)

class SignedResidualHeads(nn.Module):
    def __init__(self, width, horizons):
        super().__init__()
        self.direction = nn.Linear(width, horizons)
        self.magnitude = nn.Linear(width, horizons)

    def forward(self, x):
        direction = torch.tanh(self.direction(x))
        magnitude = F.softplus(self.magnitude(x))
        return direction * magnitude, direction, magnitude

class DCRC(nn.Module):
    def __init__(self, input_dim=11, horizons=6):
        super().__init__()
        channels = (48, 48, 48, 48, 48)
        self.encoder = nn.Sequential(*[
            CausalBlock(input_dim if i == 0 else channels[i-1], width, 3, 2**i)
            for i, width in enumerate(channels)
        ])
        self.head = SignedResidualHeads(48, horizons)
        self.receptive_field = 125

    def forward(self, x):
        return self.head(self.encoder(x.transpose(1, 2))[:, :, -1])

class ContextGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(12, 32), nn.GELU())
        self.horizon = nn.Embedding(6, 8)
        self.head = nn.Sequential(nn.Linear(45, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, context, auxiliary, logit):
        n = len(context)
        encoded = self.context(context)[:, None, :].expand(-1, 6, -1)
        horizon = self.horizon(torch.arange(6, device=context.device))[None, :, :].expand(n, -1, -1)
        delta = 2 * torch.tanh(self.head(torch.cat([encoded, horizon, auxiliary], -1)).squeeze(-1))
        return torch.sigmoid(logit + delta), delta

class ContextVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(127, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU())
        self.mean = nn.Linear(32, 8)
        self.logvar = nn.Linear(32, 8)
        self.decoder = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 123))

    def encode(self, physical, calendar, sample=False):
        encoded = self.encoder(torch.cat([physical, calendar], -1))
        mean = self.mean(encoded)
        logvar = self.logvar(encoded).clamp(-8, 8)
        latent = mean + torch.exp(.5 * logvar) * torch.randn_like(mean) if sample else mean
        reconstructed = self.decoder(torch.cat([latent, calendar], -1))
        kl = .5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        return latent, reconstructed, kl

class VCMG(ContextVAE):
    def __init__(self):
        super().__init__()
        self.gate = ContextGate()

    def forward(self, physical, calendar, auxiliary, logit, sample=False):
        latent, reconstructed, kl = self.encode(physical, calendar, sample)
        gamma, delta = self.gate(torch.cat([latent, calendar], -1), auxiliary, logit)
        return gamma, delta, reconstructed, kl

    def objective(self, physical, calendar, auxiliary, logit, base, residual, truth, sample=True):
        gamma, delta, reconstruction, kl = self(physical, calendar, auxiliary, logit, sample)
        forecast = (base + gamma * residual - truth).square().mean()
        reconstruction_error = (reconstruction - physical).square().mean()
        regularizer = delta.square().mean()
        loss = forecast + .001 * reconstruction_error + .00001 * kl + .001 * regularizer
        return loss, {"forecast_MSE": forecast.detach(), "reconstruction_MSE": reconstruction_error.detach(),
                      "KL": kl.detach(), "delta_penalty": regularizer.detach()}
