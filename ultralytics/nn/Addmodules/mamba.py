import math
from dataclasses import dataclass
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class MambaConfig:
    d_model: int
    n_layers: int
    dt_rank: Union[int, str] = 'auto'
    d_state: int = 4
    expand_factor: Union[int, float] = 1
    d_conv: int = 3

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"
    dt_scale: float = 1.0
    dt_init_floor = 1e-4

    rms_norm_eps: float = 1e-5
    bias: bool = False
    conv_bias: bool = True

    def __post_init__(self):
        self.d_inner = int(round(self.expand_factor * self.d_model))
        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class StripDepthwise(nn.Module):

    def __init__(self, c, k_strip=5):
        super().__init__()
        pad = k_strip // 2
        self.dw_h = nn.Conv2d(c, c, (1, k_strip), padding=(0, pad), groups=c, bias=False)
        self.dw_v = nn.Conv2d(c, c, (k_strip, 1), padding=(pad, 0), groups=c, bias=False)
        self.dw_l = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)

    def forward(self, x):
        return self.dw_h(x) + self.dw_v(x) + self.dw_l(x)


class LayerScale(nn.Module):
    def __init__(self, dim, init=1e-4):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init))

    def forward(self, x):
        return x * self.gamma


class CrackFFN(nn.Module):

    def __init__(self, d_model, mlp_ratio=1.0, k_strip=5):
        super().__init__()
        hidden = max(1, int(round(d_model * mlp_ratio)))
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.dw = StripDepthwise(hidden, k_strip=k_strip)
        self.norm = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x, H, W):
        B, L, _ = x.shape
        x = self.fc1(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x = self.act(self.norm(self.dw(x)))
        x = x.permute(0, 2, 3, 1).reshape(B, L, -1).contiguous()
        return self.fc2(x)


class LMamba_Block(nn.Module):


    def __init__(self, config: MambaConfig, mlp_ratio: float = 1.0,
                 k_strip: int = 5, layer_scale_init: float = 1e-4,
                 share_scan_params: bool = True):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.d_state = config.d_state
        self.d_inner = config.d_inner
        self.dt_rank = config.dt_rank
        self.K = 4


        n_param = 2 if share_scan_params else 4
        dir_index = [0, 1, 0, 1] if share_scan_params else [0, 1, 2, 3]
        self.register_buffer("dir_index", torch.tensor(dir_index, dtype=torch.long),
                             persistent=False)

        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)

        self.conv2d_strip = StripDepthwise(config.d_inner, k_strip=k_strip)
        self.act = nn.SiLU()

        self.x_proj_weight = nn.Parameter(
            torch.randn(n_param, config.dt_rank + 2 * config.d_state, config.d_inner) * 0.02
        )
        self.dt_projs_weight = nn.Parameter(
            torch.randn(n_param, config.d_inner, config.dt_rank) * (config.dt_rank ** -0.5 * config.dt_scale)
        )

        dt_bias_list = []
        for _ in range(n_param):
            dt = torch.exp(
                torch.rand(config.d_inner) * (math.log(config.dt_max) - math.log(config.dt_min))
                + math.log(config.dt_min)
            ).clamp(min=config.dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            dt_bias_list.append(inv_dt)
        self.dt_projs_bias = nn.Parameter(torch.stack(dt_bias_list, dim=0))

        A = torch.arange(1, config.d_state + 1, dtype=torch.float32)
        A = A.unsqueeze(0).repeat(config.d_inner, 1)
        A = A.unsqueeze(0).repeat(n_param, 1, 1)
        self.A_logs = nn.Parameter(torch.log(A.reshape(n_param * config.d_inner, config.d_state)))
        self.A_logs._no_weight_decay = True

        self.Ds = nn.Parameter(torch.ones(n_param * config.d_inner))
        self.Ds._no_weight_decay = True

        self.out_norm = nn.LayerNorm(config.d_inner)
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.bias)

        self.mlp = CrackFFN(config.d_model, mlp_ratio=mlp_ratio, k_strip=k_strip)

        self.ls1 = LayerScale(config.d_model, init=layer_scale_init)
        self.ls2 = LayerScale(config.d_model, init=layer_scale_init)

    def _ssm_branch(self, x, H, W):
        B, L, _ = x.shape
        xz = self.in_proj(x)
        x_f, z = xz.chunk(2, dim=-1)

        x_2d = x_f.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        x_2d = self.act(self.conv2d_strip(x_2d))

        K = self.K
        x_hw = x_2d.view(B, -1, L)
        x_wh = x_2d.transpose(2, 3).contiguous().view(B, -1, L)
        x_hwwh = torch.stack([x_hw, x_wh], dim=1)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)


        idx = self.dir_index
        x_proj_w = self.x_proj_weight.index_select(0, idx)
        dt_proj_w = self.dt_projs_weight.index_select(0, idx)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, x_proj_w)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, dt_proj_w)

        As = -torch.exp(
            self.A_logs.float().view(-1, self.d_inner, self.d_state)
            .index_select(0, idx).reshape(K * self.d_inner, self.d_state)
        )
        Ds = self.Ds.float().view(-1, self.d_inner).index_select(0, idx).reshape(K * self.d_inner)
        dt_bias = self.dt_projs_bias.float().index_select(0, idx)

        out_y = checkpoint(self._ssm_batched, xs, dts, Bs, Cs, As, Ds, dt_bias,
                           K, L, use_reentrant=False)

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1])
        wh_y = out_y[:, 1].view(B, -1, W, H).transpose(2, 3).contiguous().view(B, -1, L)
        invwh_y = inv_y[:, 1].view(B, -1, W, H).transpose(2, 3).contiguous().view(B, -1, L)
        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y

        y = y.transpose(1, 2).contiguous().view(B, L, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        return self.out_proj(y)

    def _ssm_batched(self, xs, dts, Bs, Cs, As, Ds, dt_bias, K, L):
        d_inner = self.d_inner
        d_state = self.d_state

        As = As.view(K, d_inner, d_state)
        Ds_ = Ds.view(K, d_inner)

        delta = F.softplus(dts + dt_bias.unsqueeze(0).unsqueeze(-1))

        x_t = xs.transpose(2, 3).float()
        delta_t = delta.transpose(2, 3)
        B_t = Bs.transpose(2, 3).float()
        C_t = Cs.transpose(2, 3).float()

        y = torch.zeros_like(x_t)

        for s in range(d_state):
            a_s = As[:, :, s].unsqueeze(0).unsqueeze(2)
            log_alpha = (delta_t * a_s).clamp(min=-20.0, max=0.0)
            log_alpha_cum = log_alpha.cumsum(dim=2).clamp(min=-80.0, max=80.0)

            b_s = B_t[..., s]
            inp = delta_t * b_s.unsqueeze(-1) * x_t

            decay_inv = (-log_alpha_cum).exp().clamp(max=1e6)
            h_s = log_alpha_cum.exp() * (decay_inv * inp).cumsum(dim=2)

            c_s = C_t[..., s]
            y = y + h_s * c_s.unsqueeze(-1)

        y = y + Ds_.unsqueeze(0).unsqueeze(2) * x_t
        return y.transpose(2, 3).contiguous()

    def forward(self, x, H, W):
        x = x + self.ls1(self._ssm_branch(self.norm1(x), H, W))
        x = x + self.ls2(self.mlp(self.norm2(x), H, W))
        return x


class ConvBlock(nn.Module):

    def __init__(self, c, k_strip=5):
        super().__init__()
        c_hidden = c // 2
        self.blocks = nn.Sequential(
            nn.Conv2d(c, c_hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.SiLU(),
            StripDepthwise(c_hidden, k_strip=k_strip),
            nn.BatchNorm2d(c_hidden),
            nn.SiLU(),
            nn.Conv2d(c_hidden, c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.blocks(x) + x)


class LSBlock(nn.Module):
    def __init__(self, in_channels, out_channels, k_strip=5):
        super().__init__()
        assert in_channels == out_channels
        self.conv = nn.Sequential(
            StripDepthwise(in_channels, k_strip=k_strip),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        return self.conv(x)


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class SConv(nn.Module):

    def __init__(self, c1, c2):
        super().__init__()
        c_mid = c1 * 4
        self.conv = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(),
            nn.Conv2d(c_mid, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        x = torch.cat([
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2],
        ], dim=1)
        return self.conv(x)


class C2LMamba(nn.Module):


    def __init__(self, c1, c2, n=1, d_state=4, expand_factor=1,
                 drop_path_rate=0.1, mlp_ratio=0.5, k_strip=5,
                 layer_scale_init=1e-4, max_seq_len=6400,
                 share_scan_params=True):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.n = n
        self.max_seq_len = max_seq_len

        self.proj = nn.Sequential(
            nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        ) if c1 != c2 else nn.Identity()

        self.lsblock = LSBlock(c2, c2, k_strip=k_strip)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()


        self.mamba_layers = nn.ModuleList()
        if n > 0:
            for _ in range(n):
                config = MambaConfig(
                    d_model=c2,
                    n_layers=1,
                    d_state=d_state,
                    expand_factor=expand_factor,
                    d_conv=3,
                )
                self.mamba_layers.append(
                    LMamba_Block(config, mlp_ratio=mlp_ratio,
                                 k_strip=k_strip, layer_scale_init=layer_scale_init,
                                 share_scan_params=share_scan_params)
                )
            self.final_norm = nn.LayerNorm(c2)
        else:
            self.final_norm = nn.Identity()

        self.conv_path = ConvBlock(c2, k_strip=k_strip)

    def forward(self, x):
        B, C, H, W = x.shape

        x_proj = self.proj(x)
        identity = x_proj
        X1 = self.lsblock(x_proj)

        if self.n == 0 or H * W > self.max_seq_len:
            x_out = self.conv_path(X1)
        else:
            x_seq = X1.permute(0, 2, 3, 1).reshape(B, H * W, self.c2)
            for layer in self.mamba_layers:
                x_seq = layer(x_seq, H, W)
            x_seq = self.final_norm(x_seq)
            x_out = x_seq.reshape(B, H, W, self.c2).permute(0, 3, 1, 2).contiguous()

        return identity + self.drop_path(x_out)
