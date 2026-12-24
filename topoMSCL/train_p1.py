# -*- coding: utf-8 -*-
"""模块 F：渐进式课表训练 + 损失加权

四项损失：zinb / deconv(辅助重建) / contrast / topo

⚠️ 为什么这里用【整批(full-batch)】而不是 mini-batch：
   本数据集只有 288 个细胞，整批前向在 V100 上是毫秒级。整批可以
   · 让对比损失的负样本池天然包含全部细胞（计划书 §9 指出 batch=64 时负样本只有 63 个，
     远低于 256 的经验下限，需要 memory bank —— 整批直接绕开这个问题）；
   · 让三个拓扑正则在同一份「当前」潜空间上计算，不存在 memory bank 里的陈旧邻居。
   代价是失去 mini-batch SGD 的随机正则性，用 CLEAR 增强 + Dropout + 权重衰减补偿。
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import augment_pair
from .losses import (zinb_loss, build_topo_context,
                     branch_loss, converge_loss, cycle_loss,
                     build_input_knn, phase_smooth_loss, phase_entropy_loss,
                     cycle_consistency_loss, arc_dec_loss, update_arc_centroids,
                     phase_follow_loss, direction_alignment_loss)


def seed_all(s=0, deterministic=False):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        # determinism=True 会强制 cuBLAS 走慢路径且仍有算子不支持，实测 3~5 倍代价；
        # 默认关闭。需要逐位复现时再打开并配 CUBLAS_WORKSPACE_CONFIG=:4096:8。
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


class KendallWeighting(nn.Module):
    """Kendall 同方差不确定性加权（计划书 §3.7 推荐项）。

    total = Σ_k [ exp(-log_var_k) · L_k + 0.5 · log_var_k ]
    log_var 必须 clamp：否则 exp(-log_var) 指数级爆炸。
    """

    def __init__(self, n=4, lo=-6.0, hi=6.0, init=0.0):
        super().__init__()
        self.log_vars = nn.Parameter(torch.full((n,), init))
        self.lo, self.hi = lo, hi

    def forward(self, parts):
        """parts 里 None 表示该损失当前阶段【未启用】。

        ⚠️ 这一步很关键：若把未启用的项当作 0 传进去，
           exp(-log_var)·0 + 0.5·log_var 的梯度会把 log_var 推向 −∞，
           一旦该项在下一阶段启用，权重 exp(-log_var) 就会爆炸。
        """
        out = 0.0
        for v, p in zip(self.log_vars, parts):
            if p is None:
                continue
            v = v.clamp(self.lo, self.hi)
            out = out + torch.exp(-v) * p + 0.5 * v
        return out


def vicreg_loss(z, lambda_var=1.0, lambda_cov=1.0):
    """VICReg 风格方差-协方差正则，抑制表征塌缩。"""
    zc = z - z.mean(0, keepdim=True)
    std = zc.std(0, unbiased=False) + 1e-4
    var_loss = F.relu(1.0 - std).mean()
    n, d = zc.shape
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = off.pow(2).sum() / max(d, 1)
    return lambda_var * var_loss + lambda_cov * cov_loss


def neighborhood_preserve_loss(z, x, knn_idx):
    """轻量邻域一致性：让潜在空间中的邻居距离排序接近输入空间。"""
    if knn_idx is None:
        return torch.zeros((), device=z.device)
    xf = x.squeeze(1) if x.dim() == 3 and x.shape[1] == 1 else x
    idx = knn_idx.long()
    dz = torch.norm(z.unsqueeze(1) - z[idx], dim=-1)
    dx = torch.norm(xf.unsqueeze(1) - xf[idx], dim=-1)
    dz = (dz - dz.mean()) / (dz.std(unbiased=False) + 1e-6)
    dx = (dx - dx.mean()) / (dx.std(unbiased=False) + 1e-6)
    return F.mse_loss(dz, dx)



def var_spectrum_loss(z, target_w):
    """Explicit variance-order-preserving constraint (PCA mechanism transfer):
    match normalized singular-value^2 spectrum of z to the input PCA
    explained-variance spectrum (descending). Scale-free (shares only)."""
    n, d = z.shape
    zc = z - z.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(zc)
    ev = (sv ** 2) / max(n - 1, 1)
    p = ev / ev.sum().clamp(min=1e-12)
    q = target_w.to(device=z.device, dtype=z.dtype)
    q = q / q.sum().clamp(min=1e-12)
    if q.numel() != p.numel():
        m = min(q.numel(), p.numel())
        p = p[:m] / p[:m].sum().clamp(min=1e-12)
        q = q[:m] / q[:m].sum().clamp(min=1e-12)
    return ((p - q) ** 2).sum()


def cluster_friendly_loss(z, P, tau=0.5, sep_w=0.5):
    """Dink-Net-style cluster-friendly prior: DEC soft-assignment KL to a
    sharpened target + hinge separation between cluster prototypes."""
    d2 = torch.cdist(z, P, p=2.0).pow(2)
    q = torch.softmax(-d2 / max(tau, 1e-6), dim=1)
    q2 = q.pow(2) / q.sum(1, keepdim=True).clamp(min=1e-12)
    p = q2 / q2.sum(1, keepdim=True).clamp(min=1e-12)
    kl = (p * (torch.log(p.clamp(min=1e-12)) - torch.log(q.clamp(min=1e-12)))).sum(1).mean()
    k = P.shape[0]
    if k > 1:
        pd = torch.cdist(P, P)
        mask = ~torch.eye(k, dtype=torch.bool, device=z.device)
        scale = torch.sqrt(d2.min(dim=1).values.mean()).detach() + 1e-6
        sep = F.relu(1.5 * scale - pd[mask]).pow(2).mean()
    else:
        sep = torch.zeros((), device=z.device)
    return kl + sep_w * sep, q


def spread_loss(z, P, tau=0.5, bal_w=0.1):
    """THANOS 式簇内离散度先验（轻量、无标签，用原型软指派）。
    目标：同簇样本在单位球上不要塌到一点（最小化同簇余弦相似度），
    同时保持各原型的使用率均衡（防止全部塌到单一原型）。"""
    zn = F.normalize(z, dim=1)
    d2 = torch.cdist(z, P, p=2.0).pow(2)
    q = torch.softmax(-d2 / max(tau, 1e-6), dim=1)
    W = q @ q.t()
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    W = W.masked_fill(eye, 0.0)
    W = W / W.sum().clamp(min=1e-12)
    sim = zn @ zn.t()
    l_spread = (W * sim).sum()
    pbar = q.mean(0)
    l_bal = (pbar * torch.log(pbar.clamp(min=1e-12) * P.shape[0])).sum()
    return l_spread + bal_w * l_bal, q


def pseudo_rank_loss(z, t, k=16, eps=1e-8, valid=None):
    """【P0-B 伪时间排序头】(2026-12-11) pairwise ranking loss。

    以 DPT 伪时间 t 为弱监督：对每对细胞 (i,j)，若 |t_i - t_j| 较大，
    则潜空间距离 dist(z_i, z_j) 应相应较大（单调性）。做法是抽样的
    rank-consistency：对每个锚点取伪时间最远的 k 个「远端」与最近的 k 个
    「近端」，要求远端的平均潜空间距离 > 近端，用 hinge 惩罚违反。

    与 direction_alignment_loss 的区别：后者要求 z 沿局部方向场单调行进（局部），
    这里要求全局伪时间序与测地距离一致（全局），两者互补。
    只在 direction_source != 'phase' 且给了 direction(=伪时间) 时可用。

    【P2 第三阶段】valid：可选布尔掩码 (N,)。为 True 的细胞才是「有效伪时间」，
    作为锚点计算 loss；False（如 -1=无伪时间）细胞仍可作为邻居参与排序，但不
    产生梯度。这解决「部分细胞有伪时间、其余 -1」的万级真实场景（如 hair 表皮
    分化谱系只覆盖部分细胞），避免 -1 被 argsort 误排到最前面污染全局序。
    """
    N = z.shape[0]
    kk = min(k, N - 1)
    # 【P2 第三阶段】valid 给定时，只在「有效伪时间」子集上做排序与邻居选择：
    # -1/无效伪时间的细胞既不作为锚点，也不作为近/远端候选（其伪时间无意义）。
    # 这避免 -1 被 argsort 误排到最前、以及 far 候选取到 inf 伪时间细胞导致
    # margin=inf 发散。valid=None 时退化为旧行为（对全体细胞算）。
    if valid is not None and valid.sum() > 1:
        vi = torch.nonzero(valid, as_tuple=False).squeeze(-1)       # 有效细胞下标
        return _pseudo_rank_subset(z, t, vi, k=k, eps=eps)
    # 旧行为：全体细胞
    order = torch.argsort(t)                                        # (N,) 伪时间升序
    half = kk // 2
    pos = torch.argsort(order)                                      # 每个细胞的排序位置
    near_idx = torch.zeros(N, kk, dtype=torch.long, device=z.device)
    for off in range(1, half + 1):
        near_idx[:, off - 1] = order[(pos + off).clamp(max=N - 1)]
        near_idx[:, half + off - 1] = order[(pos - off).clamp(min=0)]
    if kk % 2 == 1:
        near_idx[:, -1] = order[(pos + half + 1).clamp(max=N - 1)]
    # 远端 = 伪时间排序的两端（与锚点相差最大的 kk 个）
    far_cand = torch.cat([order[:kk].unsqueeze(0).expand(N, kk),
                          order[-kk:].unsqueeze(0).expand(N, kk)], dim=1)  # (N,2k)
    td_far = (t[far_cand] - t[:, None]).abs()                       # (N,2k)
    _, pick = td_far.topk(kk, dim=1, largest=True)
    far_idx = far_cand.gather(1, pick)                              # (N,k)

    # 每锚点到其 kk 个邻居的潜空间距离：先取邻居坐标 (N,kk,d)，再逐行算距离
    zf = z[far_idx]                                                 # (N,kk,d)
    zn = z[near_idx]                                                # (N,kk,d)
    far_d = (z.unsqueeze(1) - zf).norm(dim=-1).mean(1)              # 远端平均潜空间距离 (N,)
    near_dd = (z.unsqueeze(1) - zn).norm(dim=-1).mean(1)            # 近端平均潜空间距离 (N,)
    # hinge: 远端应 >= 近端 + margin（margin 用伪时间差的平均尺度）
    margin = td_far.gather(1, pick).mean(1).detach() * 0.05
    loss = F.relu(near_dd - far_d + margin + eps)
    return loss.mean()


def _pseudo_rank_subset(z, t, vi, k=16, eps=1e-8):
    """【P2 第三阶段】只在有效伪时间子集 vi 上做排序头（见 pseudo_rank_loss）。
    z: (N,d) 全体潜空间；t: (N,) 全体伪时间；vi: (M,) 有效细胞下标。
    只对 vi 内的细胞做近/远端选择与 loss，返回标量。
    """
    M = vi.shape[0]
    kk = min(k, M - 1)
    if kk < 1:
        return torch.zeros((), device=z.device)
    tv = t[vi]                                                      # (M,)
    order = torch.argsort(tv)                                       # (M,) 子集内升序
    half = kk // 2
    pos = torch.argsort(order)
    near_idx = torch.zeros(M, kk, dtype=torch.long, device=z.device)
    for off in range(1, half + 1):
        near_idx[:, off - 1] = order[(pos + off).clamp(max=M - 1)]
        near_idx[:, half + off - 1] = order[(pos - off).clamp(min=0)]
    if kk % 2 == 1:
        near_idx[:, -1] = order[(pos + half + 1).clamp(max=M - 1)]
    far_cand = torch.cat([order[:kk].unsqueeze(0).expand(M, kk),
                          order[-kk:].unsqueeze(0).expand(M, kk)], dim=1)  # (M,2k)
    td_far = (tv[far_cand] - tv[:, None]).abs()
    _, pick = td_far.topk(kk, dim=1, largest=True)
    far_idx = far_cand.gather(1, pick)
    # 映射回全体下标
    zf = z[vi[far_idx]]
    zn = z[vi[near_idx]]
    zv = z[vi]
    far_d = (zv.unsqueeze(1) - zf).norm(dim=-1).mean(1)
    near_dd = (zv.unsqueeze(1) - zn).norm(dim=-1).mean(1)
    margin = td_far.gather(1, pick).mean(1).detach() * 0.05
    loss = F.relu(near_dd - far_d + margin + eps)
    return loss.mean()
def supcon_loss(z1, z2, y, tau=0.1):
    """弱监督对比（SupCon）：同粗谱系为正样本。

    y 里 -1 表示无标签，这类细胞只作为负样本/被忽略的正样本，不回传梯度。
    """
    if y is None:
        return torch.zeros((), device=z1.device)
    z = torch.cat([z1, z2], 0)
    z = F.normalize(z, dim=-1)
    n = z1.shape[0]
    lab = torch.cat([y, y], 0)
    sim = (z @ z.t()) / tau
    sim = sim - sim.max(1, keepdim=True).values.detach()
    # 数值稳定的 log-softmax
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    eye = torch.eye(2 * n, device=z.device, dtype=torch.bool)
    valid = (lab >= 0)
    pos = ((lab[:, None] == lab[None, :]) & valid[:, None] & valid[None, :] & (~eye))
    pos_cnt = pos.sum(1)
    keep = pos_cnt > 0
    if keep.sum() == 0:
        return torch.zeros((), device=z.device)
    loss = -(logp * pos.float()).sum(1)[keep] / pos_cnt[keep].float()
    return loss.mean()


class NeighborHead(nn.Module):
    """邻域关系重建头：从潜变量配对预测「输入空间里是否为 kNN 邻居」。

    与 neighborhood_preserve_loss（距离秩相关）的区别：这是一个可学习的
    判别器，能表达非线性的邻域关系，梯度也更集中（不会全被大距离对主导）。
    推理时不使用这个头，它只作为「让 z 保留输入邻域信息」的辅助任务。
    """

    def __init__(self, d, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, zi, zj):
        diff = (zi - zj).abs()
        prod = zi * zj
        return self.net(torch.cat([diff, prod], -1)).squeeze(-1)


class Trainer:
    """渐进式课表 A -> B -> C -> D。

    A: 仅 L_recon        B: +λ1·L_contrast（warmup）
    C: +λ2·L_topo（warmup） D: 全损失微调
    """

    def __init__(self, model, X, counts, sf, cfg):
        self.m, self.cfg = model, cfg
        self.X = X                                   # (N,1,G) log1p 输入
        self.counts = counts                         # (N,G)   原始 counts
        self.sf = sf                                 # (N,)
        self.N = X.shape[0]
        self.dev = X.device

        # 【P2 第二阶段②】ctx_every 随 N 自适应：万级细胞时 ctx 重建的 O(N²) cdist
        # + KMeans 是主要瓶颈，而大 N 下拓扑结构每步变化更慢，可安全降低重建频率。
        # 保持小数据（N≤2000）行为不变（ctx_every 原值），N 更大时按 sqrt 缩放放大。
        _ce = int(getattr(cfg, 'ctx_every', 5))
        if self.N > 2000:
            scale = int((self.N / 2000.0) ** 0.5)
            _ce = _ce * scale
        self.ctx_every = _ce

        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.wd, betas=(0.9, 0.999))
        self.kw = None
        if cfg.weighting == 'kendall':
            self.kw = KendallWeighting(n=5).to(self.dev)   # 4 项 + 相位项
            self.opt.add_param_group({'params': list(self.kw.parameters()),
                                      'lr': cfg.lr * 0.1})

        # ⚠️ 2026-10-31 实测：lr=1e-3 恒定跑几千步，潜空间尺度会无界漂移
        #    (||z|| 3.9→19.7) 并在 ~1000 epoch 处发散成 NaN。
        #    根因：ZINB 头是 Linear(bot,G)，把权重缩小就能等价补偿 z 放大，
        #    所以 z 的整体尺度【不可辨识】，AdamW 的权重衰减压不住这个方向的漂移。
        #    余弦衰减到 1% 是最小侵入的稳定手段（配合 epochs 拉到数千步必需）。
        sched = getattr(cfg, 'sched', 'cosine')
        if sched == 'cosine':
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=max(1, int(getattr(cfg, 'epochs', 1000))),
                eta_min=cfg.lr * float(getattr(cfg, 'min_lr_frac', 0.01)))
        else:
            self.sched = None

        self.ctx = None
        self.hist = []
        self.diverged = False
        self.n_bad = 0        # 因坏梯度而被跳过的步数

        # v2: external direction field (diffusion pseudotime / principal curve /
        # simulation pseudotime). Default is the untouched v1 circular phase path.
        self.direction = getattr(cfg, 'direction', None)
        self.direction_source = getattr(cfg, 'direction_source', 'phase')
        # 【P0-B】伪时间排序头的监督目标：direction_source 非 phase 时，
        # self.direction 就是外部伪时间标量（DPT/PC/仿真 pt）。
        self.pseudotime = self.direction if (self.direction_source != 'phase'
                                             and self.direction is not None) else None
        # 【P2 第三阶段】有效伪时间掩码：-1（或 <0）表示「无伪时间」的细胞，
        # 这类细胞不参与排序头 loss（pseudo_rank_loss 的 valid 参数），但可作为
        # 邻居。万级真实数据（hair 表皮分化只覆盖部分细胞）需要它。
        self.pseudo_valid = None
        if self.pseudotime is not None:
            self.pseudo_valid = (self.pseudotime >= 0)
        self.circular_direction = bool(getattr(cfg, 'circular_direction', 0))
        self.n_arms = getattr(cfg, 'n_arms', 3)
        if self.direction is not None and not torch.is_tensor(self.direction):
            self.direction = torch.as_tensor(self.direction, dtype=torch.float32,
                                             device=self.dev)

        # 【SPAE 式相位约束】输入空间 kNN 图与潜空间无关，全程只建一次（见
        # losses.build_input_knn 的注释）。放在 __init__ 而不是每步刷，
        # 相位损失因此几乎不增加单步开销。
        self.iknn = build_input_knn(self.X, k=cfg.knn) \
            if (getattr(cfg, 'phase_topo', 0)
                or getattr(cfg, 'lam_local', 0.0) > 0
                or getattr(cfg, 'lam_nh', 0.0) > 0
                or getattr(cfg, 'lam_geo', 0.0) > 0) else None

        # 邻域关系重建头（可选）：参数单独进优化器，和主模型同 lr
        self.nh = None
        if getattr(cfg, 'lam_nh', 0.0) > 0 and self.iknn is not None:
            d_z = self.m.d + (2 if getattr(self.m, 'use_phase', False) else 0)
            self.nh = NeighborHead(d_z).to(self.dev)
            self.opt.add_param_group({'params': list(self.nh.parameters()),
                                      'lr': cfg.lr})

        # 弱标签（粗谱系），供 supcon 使用；-1 = 无标签
        # 【谱系感知重建掩码】（2026-12-11 Paul15）：cfg.marker_genes（基因索引数组）
        # + cfg.recon_beta —— 标记基因的重建 NLL 权重 = 1+beta，其余 = 1。
        # 目标：把谱系方向的小方差信号从「计数噪声主导的重建」里捞回来。
        self.gene_w = None
        if getattr(cfg, 'recon_beta', 0.0) > 0 and getattr(cfg, 'marker_genes', None) is not None:
            _G = self.X.shape[2]
            _w = torch.ones(_G, device=self.dev)
            _w[torch.as_tensor(np.asarray(cfg.marker_genes), dtype=torch.long,
                               device=self.dev)] = 1.0 + float(cfg.recon_beta)
            self.gene_w = _w
        self.sup = getattr(cfg, 'sup_labels', None)
        if self.sup is not None and not torch.is_tensor(self.sup):
            self.sup = torch.as_tensor(np.asarray(self.sup), dtype=torch.long,
                                       device=self.dev)

        # 【SPAE 交替优化】alt=2 用的弧质心。交替优化的两步：
        #   ① 每隔 alt_every 步，按当前 θ 的弧指派更新质心（在 step() 里做）
        #   ② 每步用质心把 h 拉到对应弧（arc_dec_loss）
        self.alt = int(getattr(cfg, 'alt', 0))
        self.mu_arc = None
        self.P = None
        self.cf_tau = float(getattr(cfg, 'cf_tau', 0.5))
        self.cf_sep = float(getattr(cfg, 'cf_sep', 0.5))
        self.sp_tau = float(getattr(cfg, 'spread_tau', 0.5))
        self.sp_bal = float(getattr(cfg, 'spread_bal', 0.1))

    # ---------------------------------------------------------- 课表
    def stage_weights(self, ep):
        c = self.cfg
        if ep < c.stage_a:
            return 0.0, 0.0
        if ep < c.stage_b:
            return (ep - c.stage_a) / max(1, c.stage_b - c.stage_a), 0.0
        if ep < c.stage_c:
            return 1.0, (ep - c.stage_b) / max(1, c.stage_c - c.stage_b)
        return 1.0, 1.0

    # ---------------------------------------------------------- 对比损失
    def _contrast(self, out, o1, o2):
        c = self.cfg
        q = torch.cat([F.normalize(o1['z'][:, :int(c.directclr)], dim=-1),
                       F.normalize(o2['z'][:, :int(c.directclr)], dim=-1)], 0) \
            if int(getattr(c, 'directclr', 0) or 0) > 0 else \
            torch.cat([self.m.proj(o1['z']), self.m.proj(o2['z'])], 0)   # (2N,p)
        M = q.size(0)
        cells = torch.arange(self.N, device=self.dev).repeat(2)          # 每个 view 对应哪个细胞
        arms = self.ctx.arms if self.ctx is not None else \
            torch.zeros(self.N, dtype=torch.long, device=self.dev)
        arm_row = arms[cells]

        # 【P2 分块对比】neg_pool_size>0 且 M>neg_pool 时，把 M 个 query 随机打乱后
        # 切成若干块，每块内做完整 SimCLR 对比（块内负样本），loss 取块平均。
        # 峰值显存从 O(M²) 降到 O(block²)。默认 neg_pool_size=0 关闭=旧整批版
        # （回归安全）。注：旧的「列采样」在「两视图互为正样本」设计下会退化为
        # 保留全部键、无法降显存，已废弃；分块对比才是正确做法。
        neg_pool = int(getattr(c, 'neg_pool_size', 0) or 0)
        block = neg_pool if (neg_pool > 0 and M > neg_pool) else M
        if block < M:
            perm = torch.randperm(M, device=self.dev)
            qi = q[perm]
            ci = cells[perm]
            ai = arm_row[perm]
        else:
            qi, ci, ai = q, cells, arm_row

        losses = []
        for s in range(0, M, block):
            e = min(s + block, M)
            qb = qi[s:e]                              # (B,p)
            cb = ci[s:e]                              # (B,)
            ab = ai[s:e]                              # (B,)
            B = qb.size(0)

            # 负样本权重矩阵：跨臂 -> ω（「跨臂/不同命运 = hard negative」）
            same_arm = (ab[:, None] == ab[None, :]).float()      # (B,B)
            W = torch.ones(B, B, device=self.dev)
            if c.hard_neg > 1.0:
                W = W + (c.hard_neg - 1.0) * (1.0 - same_arm)
            ta = float(getattr(c, 'type_aware', 0.0))
            if ta > 0 and self.sup is not None:
                lab_r = torch.cat([self.sup, self.sup], 0)[cb]
                same_t = ((lab_r[:, None] == lab_r[None, :])
                          & (lab_r >= 0).unsqueeze(1) & (lab_r >= 0).unsqueeze(0))
                W = W * torch.where(same_t, torch.full_like(W, 1.0 - ta),
                                    torch.ones_like(W))
            W = W * (1.0 - torch.eye(B, device=self.dev))

            # 正样本：自己的另一个视图 + 【同臂】kNN 邻居
            pos = torch.zeros(B, B, device=self.dev)
            if self.ctx is not None and c.neighbor_pos:
                # memory-safe block-local neighbor positives (equivalent to
                # dense nbr[cb][:, cb], avoids O(N^2) allocation at N>=15k)
                inv = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
                inv[cb] = torch.arange(B, device=self.dev)
                nb = inv[self.ctx.knn[cb]]
                valid = nb >= 0
                rows = torch.arange(B, device=self.dev).unsqueeze(1).expand_as(nb)
                pos[rows[valid], nb[valid]] = 1.0
                pos = pos * same_arm
            pos[(cb[:, None] == cb[None, :])] = 1.0  # 两个视图互为正样本
            pos.fill_diagonal_(0.0)

            logits = (qb @ qb.t()) / c.tau + torch.log(W.clamp(min=1e-12))
            logp = F.log_softmax(logits, dim=1)
            w = pos / pos.sum(1, keepdim=True).clamp(min=1.0)
            losses.append(-(w * logp).sum(1).mean())

        return torch.stack(losses).mean()

    # ---------------------------------------------------------- 一步
    def step(self, ep):
        c, m = self.cfg, self.m
        self.opt.zero_grad(set_to_none=True)

        out = m(self.X, self.sf)
        L = {}
        # 【借鉴 SPAE / Cyclum】loss='mse' 时主重建项换成最小二乘，直接预测 log1p 表达，
        # 不再经过 ZINB 的 softmax·sf 参数化。
        if getattr(c, 'no_recon', False):
            # 【两段式分工】（2026-12-11 Paul15 wave8）：跳过重建损失，
            # 总损失只由对比/拓扑/弱监督/邻域头承担。编码器输入已是
            # PCA 特征（--pca_input），重建目标与谱系可分性冲突（wave5/6 证据）。
            L['zinb'] = torch.zeros((), device=self.dev)
        elif getattr(c, 'loss', 'zinb') == 'mse':
            L['zinb'] = F.mse_loss(out['xrec'], self.X.squeeze(1))
        else:
            L['zinb'] = zinb_loss(self.counts, out['mu'], out['theta_nb'],
                                  out['pi'], gene_w=self.gene_w)
        L['deconv'] = (F.mse_loss(out['xhat'], self.X)
                       if out['xhat'] is not None
                       else torch.zeros((), device=self.dev))

        # 课表权重必须在算各项之前先拿到
        lam1, lam2 = self.stage_weights(ep)
        if c.l1 <= 0:
            lam1 = 0.0
        if not c.use_topo:
            lam2 = 0.0

        lam_sup = float(getattr(c, 'lam_sup', 0.0))
        lam_nh = float(getattr(c, 'lam_nh', 0.0))
        if lam_nh > 0 and int(getattr(c, 'nh_cosine', 0) or 0) > 0:
            _T = max(1, int(getattr(c, 'epochs', 300)))
            _w = float(np.clip(getattr(c, 'nh_warmup', 0.1), 0.0, 0.9))
            _t = float(np.clip(ep / max(1, _T - 1), 0.0, 1.0))
            if _t <= _w:
                lam_nh = 0.0
            else:
                _u = (_t - _w) / (1.0 - _w)
                lam_nh = lam_nh * 0.5 * (1.0 - np.cos(np.pi * _u))
        need_views = (lam1 > 0) or (lam_sup > 0)
        if need_views:
            # wave9（2026-12-11）：增强强度可调（cfg.aug_sigma/aug_mask），
            # 默认值保持原行为（0.2/0.2）——d=8 两段式冲 PCA 基线用弱增强。
            x1, x2 = augment_pair(self.X,
                                  mask_p=getattr(c, 'aug_mask', 0.2),
                                  noise_sigma=getattr(c, 'aug_sigma', 0.2))
            o1, o2 = m(x1, self.sf), m(x2, self.sf)
        if lam1 > 0:
            L['contrast'] = self._contrast(out, o1, o2)
        else:
            L['contrast'] = torch.zeros((), device=self.dev)
        # 弱监督对比（同粗谱系为正）：只在开了 lam_sup 且有标签时生效
        if lam_sup > 0 and self.sup is not None and need_views:
            L['sup'] = supcon_loss(o1['z'], o2['z'], self.sup)
        else:
            L['sup'] = torch.zeros((), device=self.dev)
        # 邻域关系重建头：正样本=输入空间 kNN，负样本=随机配对
        if lam_nh > 0 and self.nh is not None:
            z = out['z']
            N0 = self.N
            idx = self.iknn.long()
            _nneg = int(getattr(c, 'nh_neg', 0) or 0)
            zi_p = z.repeat_interleave(idx.shape[1], dim=0)
            zj_p = z[idx.reshape(-1)]
            pos_logit = self.nh(zi_p, zj_p)
            if _nneg > 0:
                neg = torch.randint(0, N0, (N0, _nneg), device=self.dev)
                zi_n = z.unsqueeze(1).expand(-1, _nneg, -1).reshape(-1, z.shape[1])
                zj_n = z[neg.reshape(-1)]
                neg_logit = self.nh(zi_n, zj_n).reshape(N0, _nneg)
                L['nh'] = (F.binary_cross_entropy_with_logits(
                               pos_logit, torch.ones_like(pos_logit))
                           + F.binary_cross_entropy_with_logits(
                               neg_logit, torch.zeros_like(neg_logit))) * 0.5
            else:
                perm = torch.randperm(N0, device=self.dev)
                neg = perm[torch.randint(0, N0, (N0,), device=self.dev)]
                neg_logit = self.nh(z, z[neg])
                L['nh'] = (F.binary_cross_entropy_with_logits(
                               pos_logit, torch.ones_like(pos_logit))
                           + F.binary_cross_entropy_with_logits(
                               neg_logit, torch.zeros_like(neg_logit))) * 0.5
        else:
            L['nh'] = torch.zeros((), device=self.dev)
        # P1-7: always-on, label-free geometry-anchor InfoNCE on input-space kNN
        _lam_geo = float(getattr(c, 'lam_geo', 0.0))
        L['geo'] = torch.zeros((), device=self.dev)
        if _lam_geo > 0 and self.iknn is not None:
            _z = F.normalize(out['z'], dim=-1)
            _idx = self.iknn.long()
            _m = int(getattr(c, 'geo_neg', 8) or 8)
            _neg = torch.randint(0, self.N, (self.N, _m), device=self.dev)
            _T = float(getattr(c, 'geo_temp', 0.2) or 0.2)
            _pos = torch.einsum('nd,ntd->nt', _z, _z[_idx]) / _T
            _negv = torch.einsum('nd,ntd->nt', _z, _z[_neg]) / _T
            _logits = torch.cat([_pos, _negv], dim=1)
            L['geo'] = -F.log_softmax(_logits, dim=1)[:, :_idx.shape[1]].mean()

        # ⚠️ 对比损失也要用 ctx 里的「臂标签 / kNN 邻居」，所以不能只在开 topo 时才构建，
        #    否则「同臂近邻为正 + 跨臂 hard negative」这两条会静默失效。
        need_ctx = (c.use_topo and lam2 > 0) or (lam1 > 0)
        if need_ctx and (self.ctx is None or ep % self.ctx_every == 0):
            if self.direction_source != 'phase' and self.direction is not None:
                from .context_v2 import build_topo_context_v2
                self.ctx = build_topo_context_v2(
                    out['z'], self.direction, k=c.knn, n_arms=self.n_arms,
                    seed=c.seed, s_thr=c.s_thr, v_thr=c.v_thr,
                    circular=self.circular_direction)
            else:
                self.ctx = build_topo_context(out['z'], out['theta'], k=c.knn,
                                              n_arms=int(self.n_arms)
                                              if str(self.n_arms).isdigit() else 3,
                                              seed=c.seed,
                                              s_thr=c.s_thr, v_thr=c.v_thr)

        if c.use_topo and lam2 > 0:
            lb = branch_loss(out['z'], self.ctx, margin=c.branch_margin) if c.use_branch \
                else torch.zeros((), device=self.dev)
            lc = converge_loss(out['z'], self.ctx, floor=c.conv_floor) if c.use_conv \
                else torch.zeros((), device=self.dev)
            if c.use_cycle:
                cyc_dir = (self.direction if (self.direction is not None
                           and self.circular_direction) else out['theta'])
                if cyc_dir is None:
                    raise SystemExit('[FATAL] --cycle 1 requires phase head or external circular direction')
                lcy, _ = cycle_loss(out['z'], cyc_dir, kappa=c.cycle_kappa)
            else:
                lcy = torch.zeros((), device=self.dev)
            # v2: topology-preserving alignment with the external direction field.
            # This is the term that actually has a stable gradient — it marches the
            # embedding monotonically along the field (branch/converge/loop geometry),
            # unlike the old role gates that collapsed to zero. Active only on the
            # external-direction path (direction_source != 'phase').
            lda = torch.zeros((), device=self.dev)
            if (self.direction_source != 'phase' and self.direction is not None
                    and self.ctx is not None and getattr(self.ctx, 'delta_knn', None) is not None):
                lda = direction_alignment_loss(out['z'], self.ctx,
                                               kappa=getattr(c, 'dir_align_kappa', 1.0))
            L['topo'] = lb + lc + lcy + getattr(c, 'lam_dir_align', 1.0) * lda
            L['dir_align'] = lda
        else:
            L['topo'] = torch.zeros((), device=self.dev)
            L['dir_align'] = torch.zeros((), device=self.dev)

        # 【SPAE 交替优化】与相位损失共用 lam2 课表（相位成形之后才介入）。
        if self.alt == 1 and out['theta'] is not None:
            L['alt'] = cycle_consistency_loss(out['z'], out['theta'],
                                              margin=c.alt_margin)
        elif self.alt == 3 and out['theta'] is not None:
            # 反向版：邻域目标由 h 给出，梯度压在 θ 上（h 保持不被搬动）
            L['alt'] = phase_follow_loss(out['z'], out['theta'],
                                        margin=c.alt_margin)
        elif self.alt == 2 and out['theta'] is not None:
            # 第 ① 步：更新弧质心（无梯度，每 alt_every 步做一次）
            if self.mu_arc is None:
                self.mu_arc = torch.zeros(3, out['z'].shape[1], device=self.dev)
            if ep % c.alt_every == 0 or float(self.mu_arc.abs().sum()) < 1e-12:
                self.mu_arc = update_arc_centroids(
                    out['z'], out['theta'], self.mu_arc, seed=c.seed)
            L['alt'] = arc_dec_loss(out['z'], out['theta'], self.mu_arc,
                                    tau=c.alt_tau, seed=c.seed)
        else:
            L['alt'] = torch.zeros((), device=self.dev)

        # 【SPAE 式相位约束】平滑 + 铺满圆周。与 topo 共用 lam2 的课表：
        # 让它在重建已经把表示组织好之后（stage_b）才介入，避免早期就把还
        # 没成形的相位压塌。
        if self.iknn is not None and out['theta'] is not None:
            L['phase'] = (c.lam_ps * phase_smooth_loss(out['theta'], self.iknn)
                          + c.lam_pe * phase_entropy_loss(out['theta']))
        else:
            L['phase'] = torch.zeros((), device=self.dev)

        # 抗塌缩 / 邻域保真（默认关闭，via --lam_vicreg / --lam_local）
        L['vic'] = torch.zeros((), device=self.dev)
        L['local'] = torch.zeros((), device=self.dev)
        if getattr(c, 'lam_vicreg', 0.0) > 0:
            L['vic'] = vicreg_loss(out['z'])
        if getattr(c, 'lam_local', 0.0) > 0 and self.iknn is not None:
            L['local'] = neighborhood_preserve_loss(out['z'], self.X, self.iknn)
        # 【P0-B 伪时间排序头】全局伪时间序一致（pairwise ranking）
        L['rank'] = torch.zeros((), device=self.dev)
        lam_rank = float(getattr(c, 'lam_rank', 0.0))
        if lam_rank > 0 and self.pseudotime is not None:
            L['rank'] = pseudo_rank_loss(out['z'], self.pseudotime,
                                         k=getattr(c, 'rank_k', 16),
                                         valid=self.pseudo_valid)

        L['vspec'] = torch.zeros((), device=self.dev)
        _lam_vs = float(getattr(c, 'lam_vspec', 0.0))
        if _lam_vs > 0 and getattr(c, 'var_target', None) is not None:
            _vw = int(getattr(c, 'vspec_warm', 0) or 0)
            if _vw > 0:
                _lam_vs = _lam_vs * min(1.0, float(ep + 1) / max(1.0, float(_vw)))
            _tw = torch.as_tensor(c.var_target, device=self.dev, dtype=torch.float32)
            _vk = int(getattr(c, 'vspec_k', 0) or 0)
            if _vk > 0:
                _tw = _tw[:_vk]
            L['vspec'] = var_spectrum_loss(out['z'], _tw)
        L['cf'] = torch.zeros((), device=self.dev)
        L['spread'] = torch.zeros((), device=self.dev)
        _lam_cf = float(getattr(c, 'lam_cf', 0.0))
        _lam_sp = float(getattr(c, 'lam_spread', 0.0))
        if (_lam_cf > 0 or _lam_sp > 0) and int(getattr(c, 'n_clusters', 0)) > 0:
            zc = out['z']
            if self.P is None:
                from sklearn.cluster import KMeans as _KM
                _kk = int(c.n_clusters)
                _lab0 = _KM(n_clusters=_kk, n_init=10,
                            random_state=int(getattr(c, 'seed', 0))).fit_predict(
                    zc.detach().cpu().numpy().astype(np.float64))
                _P = torch.zeros(_kk, zc.shape[1], device=self.dev, dtype=zc.dtype)
                for _j in range(_kk):
                    _m = torch.as_tensor(_lab0 == _j, device=self.dev)
                    _P[_j] = zc.detach()[_m].mean(0) if _m.any() else zc.detach().mean(0)
                self.P = _P
            _q = None
            if _lam_cf > 0:
                L['cf'], _q = cluster_friendly_loss(zc, self.P, tau=self.cf_tau, sep_w=self.cf_sep)
            if _lam_sp > 0:
                L['spread'], _q2 = spread_loss(zc, self.P, tau=self.sp_tau, bal_w=self.sp_bal)
                if _q is None:
                    _q = _q2
            with torch.no_grad():
                _lab = _q.argmax(1)
                _Pn = self.P.clone()
                for _j in range(_Pn.shape[0]):
                    _m = _lab == _j
                    if _m.any():
                        _Pn[_j] = 0.9 * _Pn[_j] + 0.1 * zc.detach()[_m].mean(0)
                self.P = _Pn

        _lam_geo_eff = _lam_geo
        if _lam_geo > 0 and int(getattr(c, 'geo_cosine', 0) or 0) > 0:
            _Tg = max(1, int(getattr(c, 'epochs', 300)))
            _ug = float(np.clip(ep / max(1, _Tg - 1), 0.0, 1.0))
            _lam_geo_eff = _lam_geo * 0.5 * (1.0 - np.cos(np.pi * _ug))
        if self.kw is not None:
            total = self.kw([L['zinb'] + c.w_deconv * L['deconv']
                             + getattr(c, 'lam_vicreg', 0.0) * lam2 * L['vic']
                             + getattr(c, 'lam_local', 0.0) * lam2 * L['local']
                             + lam_sup * lam1 * L['sup']
                             + lam_nh * L['nh'],
                             + _lam_geo_eff * L['geo'],
                             L['contrast'] if lam1 > 0 else None,
                             L['topo'] if lam2 > 0 else None,
                             L['phase'] if lam2 > 0 else None,
                             L['alt'] if lam2 > 0 else None])
            total = total + getattr(c, 'lam_rank', 0.0) * L['rank']
            total = total + (_lam_vs * L['vspec'] + _lam_cf * L['cf']
                              + _lam_sp * L['spread'])
        else:
            total = (L['zinb'] + c.w_deconv * L['deconv']
                     + (c.l1 * lam1) * L['contrast']
                     + (c.l2 * lam2) * L['topo']
                     + c.lam_phase * lam2 * L['phase']
                     + c.lam_alt * lam2 * L['alt']
                     + getattr(c, 'lam_vicreg', 0.0) * lam2 * L['vic']
                     + getattr(c, 'lam_local', 0.0) * lam2 * L['local']
                     + lam_sup * lam1 * L['sup']
                     + lam_nh * L['nh']
                     + _lam_geo_eff * L['geo']
                     + getattr(c, 'lam_rank', 0.0) * L['rank']
                     + _lam_vs * L['vspec']
                     + _lam_cf * L['cf']
                     + _lam_sp * L['spread'])

        total.backward()
        # 【P2 性能】坏梯度检查：把「逐参数 isfinite+all」改成一次性向量化，
        # 只做【一次】GPU→CPU 同步（原来是每参数一次同步，n2500 下每步多花 ~0.17s，
        # 是万级细胞训练「GPU 0% / CPU 单核忙等」的元凶）。
        grads = [q.grad for q in m.parameters() if q.grad is not None]
        bad_grad = False
        if grads:
            flat = torch.cat([g.reshape(-1) for g in grads])
            bad_grad = not bool(torch.isfinite(flat).all())
        if bad_grad:
            # 最后一道保险：坏梯度不落盘，只跳过这一步（而不是把整套参数污染成 NaN，
            # 让几千步的训练成果全部作废）。n_bad 会计数，若持续出现说明损失还没修干净。
            self.n_bad += 1
            self.opt.zero_grad(set_to_none=True)
            return None
        torch.nn.utils.clip_grad_norm_(m.parameters(), c.clip)
        self.opt.step()
        if self.sched is not None:
            self.sched.step()

        total_f = float(total.detach())
        if not np.isfinite(total_f):
            # NaN 熔断：不再静默把整轮训练污染成 NaN（这也是之前跑到 1000 epoch 才炸的原因）
            self.diverged = True
            raise FloatingPointError(
                'epoch %d 损失发散为 %s —— 潜空间尺度不可辨识 + 恒定 lr，'
                '请开 --sched cosine 或降低 lr' % (ep, total_f))

        rec = dict(epoch=ep, total=float(total.detach()),
                   zinb=float(L['zinb'].detach()),
                   deconv=float(L['deconv'].detach()),
                   contrast=float(L['contrast'].detach()),
                   topo=float(L['topo'].detach()),
                   dir_align=float(L['dir_align'].detach()),
                   phase=float(L['phase'].detach()),
                   alt=float(L['alt'].detach()),
                   sup=float(L['sup'].detach()),
                   nh=float(L['nh'].detach()),
                   geo=float(L['geo'].detach()),
                   vspec=float(L['vspec'].detach()),
                   cf=float(L['cf'].detach()),
                   spread=float(L['spread'].detach()),
                   lam1=lam1, lam2=lam2,
                   sdiv_abs=(float(self.ctx.sdiv.abs().mean().detach())
                             if (self.ctx is not None
                                 and getattr(self.ctx, 'sdiv', None) is not None)
                             else float('nan')),
                   th_mean=float(out['theta_nb'].mean().detach()),
                   th_max=float(out['theta_nb'].max().detach()))
        self.hist.append(rec)
        return rec


# ---------------------------------------------------------- TODO（换大数据集时）
# N > ~10k 时：
#   1) 改成 mini-batch DataLoader（num_workers>0 + persistent_workers）
#   2) 对比损失换 MomentumEncoder + queue / NNCLR 的 neighbor queue
#   3) topo 上下文改成每 T 个 epoch 用推理模式全量刷一次，拓扑损失只对 batch 内的 i 计算

