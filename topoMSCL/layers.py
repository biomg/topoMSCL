# -*- coding: utf-8 -*-
"""模块 B 的基本构件：GroupNorm / 多分支 SK(1D) 融合 / 下采样块 / 转置卷积解码器

两点刻意偏离 BatchNorm：
  1) BN 在 batch=288 下统计不稳，且两个增强视图过同一个 BN 会互相泄漏（计划书 §3.5 的 BN 泄漏坑）；
  2) 因此一律用 GroupNorm/LayerNorm。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm(c, max_groups=8):
    """对任意通道数 c 都能构造的 GroupNorm。"""
    g = min(max_groups, c)
    while c % g != 0:
        g -= 1
    return nn.GroupNorm(g, c)


class ConvBlock(nn.Module):
    """Conv1d + GroupNorm + ReLU。padding 保证 same 长度。"""

    def __init__(self, cin, cout, k=3, dilation=1):
        super().__init__()
        pad = ((k - 1) * dilation) // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation),
            group_norm(cout),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    """ConvBlock + MaxPool1d(2)。长度减半。"""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.net = nn.Sequential(ConvBlock(cin, cout, k), nn.MaxPool1d(2))

    def forward(self, x):
        return self.net(x)


class SKConv1d(nn.Module):
    """SKNet 的 1D 版（timm 的 SKAttention 改 Conv2d→Conv1d、AdaptiveAvgPool2d→1d）。

    M 个不同 kernel / dilation 的专家各产出 (B,C,L)，
    通道描述子 → 紧凑 fc → 逐专家逐通道 softmax → 加权融合：

        a_{m,c} = softmax_m(A_m · ReLU(B · GAP(Σ_m U_m)))
        V_c     = Σ_m a_{m,c} · U_{m,c}
    """

    def __init__(self, in_ch, out_ch, kernels=(3, 5, 15, 5, 5, 5),
                 dilations=(1, 1, 1, 2, 4, 8), reduction=8):
        super().__init__()
        assert len(kernels) == len(dilations)
        self.M = len(kernels)
        self.out_ch = out_ch
        self.experts = nn.ModuleList([
            ConvBlock(in_ch, out_ch, k, d) for k, d in zip(kernels, dilations)])
        hid = max(out_ch // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),       # (B,C,1)：沿基因轴做 GAP
            nn.Flatten(),
            nn.Linear(out_ch, hid), nn.ReLU(inplace=True),
            nn.Linear(hid, out_ch * self.M))

    def forward(self, x):
        Us = [e(x) for e in self.experts]              # M × (B,C,L)
        U = torch.stack(Us, dim=0).sum(0)              # 先求和再做全局描述子
        s = self.gate(U).view(-1, self.M, self.out_ch)  # (B,M,C)
        a = torch.softmax(s, dim=1).unsqueeze(-1)       # (B,M,C,1)
        V = torch.stack(Us, dim=1)                      # (B,M,C,L)
        return (V * a).sum(1)


class UpBlock(nn.Module):
    """ConvTranspose1d(k=4,s=2,p=1)：长度翻倍。"""

    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose1d(cin, cout, 4, stride=2, padding=1),
            group_norm(cout),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class DeConvDecoder(nn.Module):
    """辅助重建分支（计划书 ④）：从瓶颈特征图逐步上采样回 (B,1,G)。

    长度不保证精确整除回来，最后用线性插值对齐到 G。
    """

    def __init__(self, ch, target_len, n_up=6, ch_min=8):
        super().__init__()
        self.target_len = target_len
        layers, c = [], ch
        for _ in range(n_up):
            cout = max(c // 2, ch_min)
            layers.append(UpBlock(c, cout))
            c = cout
        self.net = nn.Sequential(*layers)
        self.tail = nn.Conv1d(c, 1, 1)

    def forward(self, h):
        h = self.net(h)
        h = F.interpolate(h, size=self.target_len, mode='linear', align_corners=False)
        return self.tail(h)          # (B,1,G)


def len_after_pools(L, n):
    """MaxPool1d(2) 重复 n 次后的长度（floor）。"""
    for _ in range(n):
        L = L // 2
    return max(L, 1)
