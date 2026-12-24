# -*- coding: utf-8 -*-
"""CLEAR 五步增强（计划书 §3.5 / §2.2）

作用在【log1p 归一化后的 (B,1,G)】上，因此 σ=0.2 的高斯噪声量与 log 尺度相称。
全流程在 GPU 上完成。
"""
import torch


def augment(x, mask_p=0.2, noise_sigma=0.2, noise_p=0.8,
            swap_p=0.10, cross_p=0.25, do_crossover=True):
    """返回一个与 x 同形状的增强视图。

    ① 随机置零 20%（模拟 dropout）
    ② 随机 80% 的基因位加 N(0, σ²)
    ③ gene swap 10%：随机 10% 的位置被另一位置的取值覆盖
    ④ crossover：随机 25% 的位置与 batch 内随机另一细胞互换（单向拷贝，等价于混合）
    """
    B, C, G = x.shape
    f = x.reshape(B, G)
    dev = x.device

    if mask_p > 0:
        f = f * (torch.rand_like(f) >= mask_p)

    if noise_sigma > 0:
        sel = (torch.rand_like(f) < noise_p)
        f = f + torch.randn_like(f) * noise_sigma * sel

    if swap_p > 0:
        n = max(1, int(G * swap_p))
        src = torch.randint(0, G, (B, n), device=dev)
        dst = torch.randint(0, G, (B, n), device=dev)
        f = f.scatter(1, dst, f.gather(1, src))

    if do_crossover and cross_p > 0 and B > 1:
        perm = torch.randperm(B, device=dev)
        sel = (torch.rand(B, G, device=dev) < cross_p)
        f = torch.where(sel, f[perm], f)

    return f.reshape(B, C, G)


def augment_pair(x, **kw):
    """两个独立的增强视图 —— InfoNCE 的正样本对。"""
    return augment(x, **kw), augment(x, **kw)
