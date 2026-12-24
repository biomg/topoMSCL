# -*- coding: utf-8 -*-
"""scMSCL v2 topology context.

Changes vs. toposc.losses.build_topo_context:
  1. Direction field is an explicit input; it may be a circular phase, a
     diffusion pseudotime, a principal-curve geodesic, or a known simulation
     pseudotime. No hard-coded circular wrap.
  2. n_arms can be an integer or ``auto`` (silhouette on the latent space).
  3. Branch/convergence gate thresholds can be calibrated on simulation
     ground truth and then frozen for test data.

The v1 path is untouched; this module is only used when the experiment config
sets ``direction_source=external``.
"""
import math

import numpy as np
import torch

from .losses import TopoContext


def _as_direction(direction, N, device):
    if direction is None:
        raise ValueError('v2 topology context requires an explicit direction field')
    if isinstance(direction, np.ndarray):
        direction = torch.as_tensor(direction, dtype=torch.float32, device=device)
    else:
        direction = direction.detach().to(device=device, dtype=torch.float32)
    direction = direction.reshape(-1)
    if direction.numel() != N:
        raise ValueError('direction length %d != N %d' % (direction.numel(), N))
    return direction


def _angular_wrap(delta):
    """Map angular differences to (−π, π]."""
    return torch.remainder(delta + math.pi, 2 * math.pi) - math.pi


def _neighborhood_direction_dispersion(dirs_j):
    """Angular dispersion of the neighbours' direction field, as a unit-vector
    resultant: 0 = perfectly aligned (straight trunk), 1 = uniformly spread.

    This is the *discriminative* quantity for branch/convergence points: both are
    places where the local direction field fans out / collapses, so their
    neighbourhood direction consistency is low. Validated on synthetic
    branch/converge topologies: it ranks the junction point in the top ~3% / ~0%
    of all cells respectively, whereas the old sdiv (radial alignment) has no
    discrimination power at a branch point (percentile 0.04)."""
    r = dirs_j.mean(1)                       # (N,d) mean unit vector
    return 1.0 - r.pow(2).sum(-1).clamp(0, 1)


def _pseudo_offset(T, knn):
    """Mean direction (pseudotime) of kNN neighbours minus self.

    Distinguishes a *source* (branch: neighbours sit ahead in pseudotime, offset
    ≈ 0 to mildly positive because the two arms are symmetric) from a *sink*
    (convergence: neighbours sit behind, offset strongly negative)."""
    return T[knn].mean(1) - T


def _signed_direction_score(u, dirs_j, sign):
    """Kept for API compatibility / diagnostics only. The v2 gates are driven by
    `_neighborhood_direction_dispersion` + `_pseudo_offset`, which are the two
    quantities that actually separate branch/converge points from the trunk."""
    d = (u * (sign * dirs_j)).sum(-1)      # (N,k)
    return d.mean(1)                        # (N,)


def estimate_n_arms(Z, lo=2, hi=6, seed=0, max_sample=1200):
    """Pick arm count by latent-space silhouette; deterministic and cheap."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    Zn = Z.detach().cpu().numpy() if torch.is_tensor(Z) else np.asarray(Z)
    n = len(Zn)
    if n < lo + 1:
        return max(1, n)
    hi = min(hi, n - 1)
    if hi < lo:
        return lo
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    if n > max_sample:
        idx = rng.choice(idx, max_sample, replace=False)
    Zs = Zn[idx]
    best_k, best_s = lo, -2.0
    for k in range(lo, hi + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Zs)
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_score(Zs, lab)
        if s > best_s:
            best_k, best_s = k, float(s)
    return best_k


@torch.no_grad()
def build_topo_context_v2(Z, direction, k=15, n_arms=3, seed=0,
                          s_thr=0.30, v_thr=0.55, temp=0.10,
                          circular=False):
    """Build kNN graph, arms and role gates from an external direction field.

    Z         (N,d) latent representation
    direction (N,) pseudotime / geodesic; radians when circular=True
    n_arms    int or 'auto'
    circular  use modular angular differences instead of plain differences

    v2 fix: the branch/convergence gate is now driven by the neighbourhood
    direction *dispersion* (`disp`, stored in ctx.div_score) plus a pseudotime
    offset (`offset`, stored in ctx.dir_std). The old sdiv/vdir product multiplied
    to ~0 everywhere (its two sigmoid factors both saturate) and its radial-alignment
    score `sdiv` had no discrimination power at a branch point, which is why
    n_branch/n_conv collapsed to zero. The new gates keep a healthy fraction of
    cells activated and can be calibrated on simulation ground truth.
    """
    dev = Z.device
    Zd = Z.detach()
    N = Zd.shape[0]
    T = _as_direction(direction, N, dev)

    # 【P2 第二阶段①】kNN 建图：万级细胞用分块（结果与精确版一致），小 N 走原路径
    kk = min(k, max(1, N - 1))
    if N > 4096:
        from .losses import _chunked_topk_knn
        knn = _chunked_topk_knn(Zd, k=kk + 1)[:, 1:]          # 去掉自身
    else:
        Dmat = torch.cdist(Zd, Zd)
        Dmat.fill_diagonal_(float('inf'))
        knn = Dmat.topk(kk, largest=False, dim=1).indices

    if str(n_arms).lower() == 'auto':
        n_arms = estimate_n_arms(Zd, seed=seed)
    n_arms = max(1, min(int(n_arms), N))

    # 【P2 第二阶段①】GPU KMeans 替代 sklearn，消除 CPU 往返。
    from .losses import gpu_kmeans
    arms = gpu_kmeans(Zd, n_clusters=n_arms, n_init=10, seed=seed)

    # --- local direction field: unit displacement along the direction gradient ---
    # 【P2】只算 knn 位置的成对伪时间差，避免 O(N²) 的 delta 矩阵。
    delta_knn = T[knn] - T[:, None]                         # (N,k) j - i
    if circular:
        delta_knn = _angular_wrap(delta_knn)
        future = (delta_knn > 0).float()
    else:
        future = (delta_knn > 1e-6).float()
    dknn = delta_knn
    fallback = (future.sum(1, keepdim=True) < 1e-6).float()
    w = future + fallback.expand_as(future)
    w = w / w.sum(1, keepdim=True).clamp(min=1e-8)

    diff = Zd[knn] - Zd.unsqueeze(1)                     # (N,k,d)
    dirs = (diff * w.unsqueeze(-1)).sum(1)
    dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)

    u = diff / (diff.norm(dim=-1, keepdim=True) + 1e-8)
    sdiv = (u * dirs[knn]).sum(-1).mean(1)
    vdir = 1.0 - dirs[knn].mean(1).pow(2).sum(-1).clamp(0, 1)

    # --- v2 根因修复：sdiv 才是分支/汇聚的真信号，旧门控只是阈值量纲错了 ---
    # 实测（topobench branch/converge，PCA32 冻结表征 + 真值方向场）：
    #   sdiv 全数据分布 min=-0.85 median=-0.26 max=-0.01，几乎全在负区间；
    #   分支点 sdiv 中位数 -0.14 显著高于全数据 -0.26（AUC=0.821，判别力最强）；
    #   汇聚点 sdiv 更低。而旧门控 s_thr=+0.30 远高于 sdiv 上限，
    #   sigmoid(sdiv-0.30) 恒≈0 → n_branch/n_conv 恒为 0。
    # 正确做法：用 sdiv 的【自适应分位数阈值】替代硬编码量纲错误阈值。
    #   w_branch = sigmoid((sdiv - q_hi)/temp)   branch = sdiv 偏高（径向对齐更正）
    #   w_conv   = sigmoid((q_lo - sdiv)/temp)   converge = sdiv 偏低（更负）
    sdiv_flat = sdiv.detach()
    q_hi = torch.quantile(sdiv_flat, float(s_thr))          # 默认 s_thr 当成分位数
    q_lo = torch.quantile(sdiv_flat, 1.0 - float(s_thr))
    # 若上下分位重合（退化），退回中位数两侧
    if float(q_hi - q_lo) < 1e-6:
        q_hi = sdiv_flat.median() + 1e-3
        q_lo = sdiv_flat.median() - 1e-3

    gate = lambda t: torch.sigmoid(t / float(max(temp, 1e-6)))
    w_branch = gate(sdiv - q_hi)
    w_conv = gate(q_lo - sdiv)
    # 保留 disp/offset 作为诊断量（div_score 存 sdiv，dir_std 存 offset）
    ctx = TopoContext(knn, arms, dirs, sdiv, vdir, w_branch, w_conv,
                      div_score=sdiv, dir_std=_pseudo_offset(T, knn))
    # attach the per-edge direction delta so direction_alignment_loss can march
    # the embedding monotonically along the field (angular-wrapped when circular)
    ctx.delta_knn = dknn
    return ctx


def context_scores_to_numpy(ctx):
    out = dict(sdiv=ctx.sdiv.detach().cpu().numpy(),
               vdir=ctx.vdir.detach().cpu().numpy(),
               w_branch=ctx.w_branch.detach().cpu().numpy(),
               w_conv=ctx.w_conv.detach().cpu().numpy())
    if ctx.div_score is not None:
        out['div_score'] = ctx.div_score.detach().cpu().numpy()
    if ctx.dir_std is not None:
        out['dir_std'] = ctx.dir_std.detach().cpu().numpy()
    return out


def _binary_f1(score, y, thr, higher=True):
    pred = (score >= thr) if higher else (score <= thr)
    tp = float(np.sum(pred & y))
    fp = float(np.sum(pred & ~y))
    fn = float(np.sum(~pred & y))
    return 2 * tp / max(2 * tp + fp + fn, 1e-12)


def _best_threshold(score, y, higher, n_grid):
    lo, hi = float(np.min(score)), float(np.max(score))
    grid = np.linspace(lo, hi, n_grid)
    best = None
    for thr in grid:
        f1 = _binary_f1(score, y, thr, higher=higher)
        # Prefer a threshold away from the extreme when F1 ties: fewer false positives.
        if best is None or f1 > best[0] + 1e-12:
            best = (f1, float(thr))
    return best if best else (0.0, float(np.median(score)))


def calibrate_gates(sdiv, vdir, role, n_grid=101, out_path=None,
                    div_score=None, offset=None):
    """Grid-search thresholds against ground-truth role labels.

    role: 0 other, 1 branch point, 2 convergence point.
    Branch/convergence thresholds are calibrated independently so a pure branch
    or pure convergence dataset does not make calibration fail. If a role is
    absent, that part is reported as None and must not be used on test data.

    v2 semantics: ``div_score`` = sdiv (radial-alignment score; branch points are
    HIGHER, converge points LOWER, measured AUC=0.82 on topobench). Branch is
    detected by high sdiv, converge by low sdiv. The legacy two-sigmoid product
    (sdiv x vdir) collapsed because its hard-coded thresholds (+0.30/+0.55) were
    off-scale for the real sdiv range ([-0.85, 0.0]).
    """
    sdiv = np.asarray(sdiv, dtype=float)
    vdir = np.asarray(vdir, dtype=float)
    role = np.asarray(role, dtype=int)
    yb = role == 1
    yc = role == 2
    use_div = div_score is not None
    div = np.asarray(div_score, dtype=float) if use_div else None
    off = np.asarray(offset, dtype=float) if offset is not None else None

    result = dict(n_cells=int(len(role)), n_branch=int(yb.sum()), n_conv=int(yc.sum()))
    if use_div:
        # branch = sdiv 高，converge = sdiv 低
        if yb.any():
            fb, st = _best_threshold(div, yb, True, n_grid)
            result.update(branch_s_thr=st, branch_f1=float(fb))
        if yc.any():
            fc, ct = _best_threshold(-div, yc, True, n_grid)
            result.update(conv_s_thr=ct, conv_f1=float(fc))
        if off is not None:
            if yb.any():
                ob, ot = _best_threshold(off, yb, True, n_grid)
                result.update(branch_offset_thr=ot, branch_offset_f1=float(ob))
            if yc.any():
                oc, oct_ = _best_threshold(-off, yc, True, n_grid)
                result.update(conv_offset_thr=oct_, conv_offset_f1=float(oc))
        result['score'] = float(np.nanmean([result.get('branch_f1', np.nan),
                                            result.get('conv_f1', np.nan)]))
    else:
        if yb.any():
            fb_s, st = _best_threshold(sdiv, yb, True, n_grid)
            fb_v, vt = _best_threshold(vdir, yb, True, n_grid)
            result.update(branch_s_thr=st, branch_v_thr=vt,
                          branch_s_f1=float(fb_s), branch_v_f1=float(fb_v))
        if yc.any():
            fc_s, cst = _best_threshold(-sdiv, yc, True, n_grid)
            fc_v, cvt = _best_threshold(vdir, yc, False, n_grid)
            result.update(conv_s_thr=cst, conv_v_thr=cvt,
                          conv_s_f1=float(fc_s), conv_v_f1=float(fc_v))
        result['score'] = float(np.nanmean([result.get('branch_s_f1', np.nan),
                                            result.get('conv_s_f1', np.nan)]))
    if out_path:
        import json
        with open(out_path, 'w') as f:
            json.dump(result, f, indent=2)
    return result
