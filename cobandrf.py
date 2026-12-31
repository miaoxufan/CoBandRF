"""CoBandRF for joint registration and fusion of two single-channel images."""
import torch
from torch import nn
import torch.nn.functional as F


def warp(image, flow):
    _, _, h, w = image.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype),
                            torch.arange(w, device=image.device, dtype=image.dtype), indexing='ij')
    grid = torch.stack((xx, yy), -1)[None] + flow.permute(0, 2, 3, 1)
    grid = 2 * grid / image.new_tensor([w-1, h-1]) - 1
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='border', align_corners=True)


def resize_flow(flow, size):
    h, w = flow.shape[-2:]
    nh, nw = size
    return F.interpolate(flow, size=size, mode='bilinear', align_corners=True) * flow.new_tensor(
        [(nw-1)/(w-1), (nh-1)/(h-1)])[None, :, None, None]


def blur(x, sigma):
    radius = int(3*sigma)
    t = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t.square()/(2*sigma*sigma))
    k = k / k.sum()
    kernel = (k[:, None]*k[None, :])[None, None].expand(x.shape[1], 1, -1, -1)
    return F.conv2d(F.pad(x, (radius,)*4, mode='reflect'), kernel, groups=x.shape[1])


def bands(x):
    low, fine = blur(x, 3.0), blur(x, 1.0)
    return torch.cat((low, fine-low, x-fine), 1)


class Block(nn.Sequential):
    def __init__(self, ci, co, dilation=1):
        super().__init__(nn.Conv2d(ci, co, 3, padding=dilation, dilation=dilation),
                         nn.GroupNorm(4, co), nn.SiLU(), nn.Conv2d(co, co, 3, padding=1),
                         nn.GroupNorm(4, co), nn.SiLU())


class CoBandRF(nn.Module):
    """Predict a backward displacement field, aligned source and fused image."""

    def __init__(self):
        super().__init__()
        channels = (16, 32, 64)

        def encoder():
            return nn.ModuleList([Block(1, 16), Block(16, 32), Block(32, 64)])

        self.mri_encoder = encoder()
        self.src_encoder = encoder()
        self.reg = nn.ModuleList([
            nn.Sequential(Block(2 * c + 2, c), nn.Conv2d(c, 2, 3, padding=1))
            for c in channels
        ])
        self.band_encoders = nn.ModuleList([Block(3, 16) for _ in range(3)])
        self.context = nn.Sequential(Block(48, 16, dilation=2), Block(16, 16, dilation=4))
        self.routes = nn.Conv2d(16, 9, 1)
        self.corrections = nn.ModuleList([
            nn.Sequential(Block(33, 16), nn.Conv2d(16, 1, 1)) for _ in range(3)
        ])
        for head in (*self.reg, *self.corrections):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _register(self, fixed, moving):
        pyramid = []
        a, b = fixed, moving
        for enc_a, enc_b in zip(self.mri_encoder, self.src_encoder):
            if pyramid:
                a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
            a, b = enc_a(a), enc_b(b)
            pyramid.append((a, b))

        flow = fixed.new_zeros(fixed.size(0), 2, *a.shape[-2:])
        for (a, b), head in zip(reversed(pyramid), reversed(self.reg)):
            if flow.shape[-2:] != a.shape[-2:]:
                flow = resize_flow(flow, a.shape[-2:])
            inputs = torch.cat((a, warp(b, flow), flow), dim=1)
            flow = flow + 2 * head(inputs).tanh()
        return flow

    def forward(self, fixed, moving):
        """Accept matching N x 1 x H x W tensors in [0, 1]."""
        if fixed.shape != moving.shape or fixed.ndim != 4 or fixed.size(1) != 1:
            raise ValueError("Expected two matching single-channel image batches")
        n, _, h, w = fixed.shape
        if min(h, w) < 32:
            raise ValueError("Both spatial dimensions must be at least 32")

        flow = self._register(fixed, moving)
        registered = warp(moving, flow)
        a, b = bands(fixed), bands(registered)
        unit = torch.ones_like(fixed)
        features = torch.stack([
            enc(torch.cat((a[:, i:i+1], b[:, i:i+1], unit), dim=1))
            for i, enc in enumerate(self.band_encoders)
        ], dim=1)

        # Each target row normalizes over the three source bands.
        context = self.context(features.flatten(1, 2))
        routing = self.routes(context).reshape(n, 3, 3, h, w).softmax(dim=2)
        routed = torch.einsum("bijhw,bjchw->bichw", routing, features)
        residuals = torch.cat([
            head(torch.cat((features[:, i], routed[:, i], unit), dim=1))
            for i, head in enumerate(self.corrections)
        ], dim=1).tanh()
        delta = residuals * residuals.new_tensor([0.3, 0.2, 0.2])[None, :, None, None]
        fused = (fixed + registered) * 0.5 + delta.sum(dim=1, keepdim=True)
        return dict(fused=fused.clamp(0, 1), registered=registered, flow=flow,
                    routing=routing, band_delta=delta)
