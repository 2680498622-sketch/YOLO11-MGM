import torch
import torch.nn as nn


class StripDepthwise(nn.Module):

    def __init__(self, c, k_strip=5):
        super().__init__()
        pad = k_strip // 2
        self.dw_h = nn.Conv2d(c, c, (1, k_strip), padding=(0, pad), groups=c, bias=False)
        self.dw_v = nn.Conv2d(c, c, (k_strip, 1), padding=(pad, 0), groups=c, bias=False)
        self.dw_l = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)

    def forward(self, x):
        return self.dw_h(x) + self.dw_v(x) + self.dw_l(x)


class LayerScale2d(nn.Module):
    def __init__(self, dim, init=1e-4):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), init))

    def forward(self, x):
        return x * self.gamma


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class VSSBlock(nn.Module):


    def __init__(self, hidden_dim, mlp_ratio=1.0, drop_path=0.0,
                 layer_scale_init=1e-4, k_strip=5):
        super().__init__()


        self.norm1 = nn.BatchNorm2d(hidden_dim)
        self.spatial = nn.Sequential(
            StripDepthwise(hidden_dim, k_strip=k_strip),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
        )
        self.ls1 = LayerScale2d(hidden_dim, layer_scale_init)
        self.drop_path1 = DropPath(drop_path)


        hidden = int(hidden_dim * mlp_ratio)
        self.norm2 = nn.BatchNorm2d(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden_dim, 1, bias=False),
        )
        self.ls2 = LayerScale2d(hidden_dim, layer_scale_init)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.spatial(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.ffn(self.norm2(x))))
        return x


class GESSM(nn.Module):


    def __init__(self, c1, c2=None, e=0.5, num_blocks=1, drop_path=0.1):
        super().__init__()
        if c2 is None:
            c2 = c1

        c_hidden = max(int(c1 * e), 16)

        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, c_hidden, 1, bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.SiLU(),
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(c1, c_hidden, 1, bias=False),
            nn.BatchNorm2d(c_hidden),
            nn.SiLU(),
        )

        self.blocks = nn.ModuleList([
            VSSBlock(c_hidden, mlp_ratio=1.0, drop_path=drop_path, k_strip=5)
            for _ in range(num_blocks)
        ])


        concat_c = c_hidden * (1 + num_blocks)
        self.cv3 = nn.Sequential(
            nn.Conv2d(concat_c, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

        self.shortcut = (c1 == c2)

    def forward(self, x):
        y1 = self.cv1(x)
        curr = self.cv2(x)
        outs = [y1]
        for block in self.blocks:
            curr = block(curr)
            outs.append(curr)
        out = self.cv3(torch.cat(outs, dim=1))
        return out + x if self.shortcut else out
