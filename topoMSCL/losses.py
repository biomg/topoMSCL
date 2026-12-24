# -*- coding: utf-8 -*-
"""模块 C/D/E：ZINB 重建损失、拓扑感知对比损失、三项拓扑保持正则

⚠️ 对计划书 §3.6(c)「辅 A：holonomy 闭合」的一处【数学纠正】：
   计划书原文写 L_hol = Σ_cycles || Σ_{(v→v')∈cycle} (z_{v'} - z_v) ||²。
   但环路中每个顶点恰好进出各一次，系数 +1 与 −1 相消：
       (z_B−z_A)+(z_C−z_B)+(z_A−z_C) ≡ 0
   即【任何环上这个量恒等于 0】，梯度恒为 0，该项完全没有约束力。
   真正有约束力的是「用可学习的传输算子做平行移动」版本的 holonomy，
   那需要一个矩阵的 edge-wise  transport。

   本实现的替代（有梯度、且直接对应评测指标）：见 `cycle_loss`
       L_close = relu(gap − κ·median_step)/median_step     首尾距不超过 κ 倍典型步长
       L_even  = std(steps)/mean(steps)                    相邻步长均匀 → 防相位塌陷
   它就是评测指标「循环闭合度」的可微版本，loss 与 metric 同源。
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ 分块 kNN（P2 mini-batch 万级细胞前置）
@torch.no_grad()
def _chunked_topk_knn(P, k=15, chunk=2048):
    """分块精确 kNN：结果与一次性 torch.cdist(...).topk(k) 完全一致，但显存峰值
    从 O(N²) 降到 O(N·chunk)，让万级细胞（N≥1e4）也能建图。

    P: (N,D) 点集。逐块对「查询行」算到全部点的距离，只保留每行前 k 近（含自身）。
    返回 (N,k) 的索引张量，对角线（自身）不置 inf —— 调用方按需自行处理，
    与旧代码 `D.fill_diagonal_(inf)` 的语义保持一致（见下方两个调用点）。
    """
    N = P.shape[0]
    if N <= chunk:
        D = torch.cdist(P, P)
        return D.topk(k, largest=False, dim=1).indices
    dev = P.device
    kk = min(k, N)
    best_val = torch.full((N, kk), float('inf'), device=dev)
    best_idx = torch.zeros((N, kk), dtype=torch.long, device=dev)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        Dblk = torch.cdist(P[s:e], P)                 # (chunk, N)
        v, i = Dblk.topk(kk, largest=False, dim=1)
        # 合并：把当前块的 kk 近邻与已有最优拼接后重取 topk，保证全局前 k
        cat_v = torch.cat([best_val[s:e], v], dim=1)
        cat_i = torch.cat([best_idx[s:e], i], dim=1)
        vv, ii = cat_v.topk(kk, largest=False, dim=1)
        best_val[s:e] = vv
        best_idx[s:e] = cat_i.gather(1, ii)
    return best_idx


# ------------------------------------------------------------------ GPU KMeans（P2 第二阶段①：消除 CPU 往返）
@torch.no_grad()
def gpu_kmeans(P, n_clusters=3, n_init=10, max_iter=30, tol=1e-4, seed=0):
    """GPU 端 KMeans（Lloyd 迭代 + kmeans++ 初始化），替代 sklearn KMeans 的
    CPU 往返。对小 k（如 n_arms=3）几十步内收敛，且全程在 GPU 上。

    P: (N,D) 张量（任意 device）。返回 (N,) 的簇标签 long 张量（在原 device 上）。
    与 sklearn 的差异：初始化用 kmeans++（带 seed 确定性），结果在数值上接近
    但不保证逐点一致 —— 拓扑上下文只用 KMeans 做「无监督臂标签」，对具体
    簇编号的微小抖动不敏感（后续都走 soft 门控 / hard-negative 权重）。
    """
    dev = P.device
    X = P.detach().to(dev, dtype=torch.float32)
    N, D = X.shape
    k = min(int(n_clusters), N)
    if k <= 1:
        return torch.zeros(N, dtype=torch.long, device=dev)
    g = torch.Generator(device='cpu').manual_seed(seed)
    best_inertia = float('inf')
    best_labels = None
    for _ in range(int(n_init)):
        # kmeans++ 初始化
        idx = torch.randint(0, N, (1,), generator=g, device='cpu').item()
        cents = X[idx:idx + 1].clone()
        for _ in range(k - 1):
            d2 = torch.cdist(X, cents).pow(2).min(dim=1).values      # (N,)
            d2 = d2.clamp(min=1e-12)
            # 用 CPU 随机以保证与 seed 强相关（torch.multinomial 需概率归一）
            probs = (d2 / d2.sum()).cpu().numpy()
            nxt = int(np.random.RandomState(seed + len(cents)).choice(N, p=probs))
            cents = torch.cat([cents, X[nxt:nxt + 1]], dim=0)
        # Lloyd 迭代
        prev = None
        for _ in range(max_iter):
            d = torch.cdist(X, cents)                                 # (N,k)
            lab = d.argmin(dim=1)
            new_cents = torch.stack([X[lab == j].mean(0)
                                     if (lab == j).any() else X[torch.randint(0, N, (1,), generator=g, device='cpu').item()]
                                     for j in range(k)], dim=0)
            shift = (new_cents - cents).norm(dim=1).max().item()
            cents = new_cents
            if shift < tol:
                break
            if prev is not None and torch.equal(lab, prev):
                break
            prev = lab.clone()
        d = torch.cdist(X, cents)
        lab = d.argmin(dim=1)
        inertia = float(d.gather(1, lab[:, None]).pow(2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = lab
    return best_labels


# ------------------------------------------------------------------ ZINB
def zinb_loss(x, mu, theta, pi, eps=1e-8, gene_w=None):
    """负对数似然。x 为原始 counts。

    NB(mu, theta) 的 pmf： Γ(x+θ)/(Γ(θ)Γ(x+1)) · (θ/(θ+μ))^θ · (μ/(θ+μ))^x
    取负对数得（这就是下面 nb 的实现）：
        nb = lgamma(θ) + lgamma(x+1) − lgamma(x+θ)
             + θ·[log(θ+μ) − log θ]
             + x·[log(θ+μ) − log μ]

    ⚠️ 研究计划 §3.4 的原始片段把后两项写成了
           + θ·[log θ − log(θ+μ)] + x·[log μ − log(θ+μ)]
       符号与上面相反 ⇒ 得到的其实是【+log P】而不是 −log P。
       本实现照抄时踩了这个坑，症状是"损失一路降到 −960"（正常 NLL 应 ≥ 0），
       等价于在【最大化】似然、且不受 pmf ≤ 1 的约束牵制，训练完全失效。
       已修正，并用 scipy.stats.nbinom 做了逐点对照（见 test_zinb.py）。
    """
    nb = (torch.lgamma(theta + eps) + torch.lgamma(x + 1.0) - torch.lgamma(x + theta + eps)
          + theta * (torch.log(theta + mu + eps) - torch.log(theta + eps))
          + x * (torch.log(theta + mu + eps) - torch.log(mu + eps)))
    # x = 0 : −log(π + (1−π)·P_NB(0)) = −log(π + (1−π)·exp(−nb))
    case_zero = -torch.logaddexp(torch.log(pi), torch.log1p(-pi) - nb)
    # x > 0 : −log((1−π)·P_NB(x)) = −log(1−π) + nb
    case_nonz = -torch.log1p(-pi) + nb
    elem = torch.where(x < 1e-8, case_zero, case_nonz)
    if gene_w is None:
        return elem.mean()
    # 【谱系感知重建掩码】（2026-12-11 Paul15）：对谱系标记基因加重重建。
    # 归一化因子 gene_w.mean() 保证权重全 1 时与旧行为严格一致（尺度不漂）。
    return (elem * gene_w[None, :]).mean() / gene_w.mean()


# ------------------------------------------------------------------ 拓扑感知对比
def contrast_loss(q, keys, pos_mask, hard_w=None, tau=0.2):
    """多正样本版 InfoNCE。

    q        (Bq,p)  归一化查询
    keys     (Nk,p)  归一化键
    pos_mask (Bq,Nk) 0/1，每行至少一个正样本
    hard_w   (Nk,)   负样本权重（跨臂 hard negative 取 ω>1），None 表示全 1
    实践:I_i^+ 用「对角 + 同臂 kNN 邻居」，皮肤科默认 InfoNCE 只有对角。
    """
    logits = (q @ keys.t()) / tau                      # (Bq,Nk)
    if hard_w is not None:
        logits = logits + torch.log(hard_w)[None, :]   # 负样本加权等价于 logit 平移
    logp = F.log_softmax(logits, dim=1)
    w = pos_mask / pos_mask.sum(1, keepdim=True).clamp(min=1.0)
    return -(w * logp).sum(1).mean()


# ------------------------------------------------------------------ 拓扑上下文
class TopoContext:
    """每 T 步从（detached）潜空间估计一次：kNN 图 / 臂标签 / 局部方向 / 角色软门控。

    计划书 §3.6 Step1–Step2 的落地：
      · 无 RNA velocity，用【伪时间梯度】代替局部方向 d_j（计划书允许的替代）
      · 分支点 = 方向朝外(s>0) 且 方向发散(VarDir 高)
      · 汇聚点 = 方向朝内(s<0) 且 方向收敛(VarDir 低)
      · 用 sigmoid 软门控而不是硬分类（计划书建议：训练早期避免误判）
    """

    def __init__(self, knn, arms, dirs, sdiv, vdir, w_branch, w_conv,
                 div_score=None, dir_std=None):
        self.knn, self.arms = knn, arms
        self.dirs, self.sdiv, self.vdir = dirs, sdiv, vdir
        self.w_branch, self.w_conv = w_branch, w_conv
        # v2: 方向发散度(div_score)与伪时间偏移(dir_std)驱动门控，可为 None(v1 路径)
        self.div_score = div_score
        self.dir_std = dir_std


@torch.no_grad()
def build_topo_context(Z, theta, k=15, n_arms=3, seed=0,
                       s_thr=0.30, v_thr=0.55, temp=0.10):
    """Z: (N,d) 潜变量；theta: (N,) 相位 ∈ (−π,π]。"""
    dev = Z.device
    Zd = Z.detach()
    N, D = Zd.shape
    if N > 4096:
        # 万级细胞：分块建图（结果与精确版一致），并剔除自身对角线。
        knn = _chunked_topk_knn(Zd, k=k + 1)[:, 1:]          # (N,k)
    else:
        Dmat = torch.cdist(Zd, Zd)
        Dmat.fill_diagonal_(float('inf'))
        knn = Dmat.topk(k, largest=False, dim=1).indices      # (N,k)

    # --- 臂标签：潜空间 KMeans（无监督，用于跨臂 hard negative 与分支臂分离）---
    from sklearn.cluster import KMeans
    Zn = Zd.cpu().numpy()
    arms_np = KMeans(n_clusters=n_arms, n_init=10, random_state=seed).fit_predict(Zn)
    arms = torch.as_tensor(arms_np, dtype=torch.long, device=dev)

    # --- 局部方向 d_j：伪时间梯度的有限差分估计 ---
    T = theta.detach()
    Tj_Ti = T[None, :] - T[:, None]                              # (N,N)
    delta = torch.remainder(Tj_Ti, 2 * math.pi)                  # ∈ [0,2π)  j 相对 i 的前进角
    dknn = delta.gather(1, knn)                                  # (N,k)
    future = (dknn < math.pi).float()                            # 取「未来」那一侧的邻居
    fallback = (future.sum(1, keepdim=True) < 1e-6).float()
    w = future + fallback.expand_as(future)                      # 全空的退化情况退回全部邻居
    w = w / w.sum(1, keepdim=True).clamp(min=1e-8)

    diff = Zd[knn] - Zd.unsqueeze(1)                             # (N,k,d)
    dirs = (diff * w.unsqueeze(-1)).sum(1)
    dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)

    # --- s_i：邻域位移方向与该邻居自身前进方向的一致性 ---
    u = diff / (diff.norm(dim=-1, keepdim=True) + 1e-8)          # (N,k,d)
    sdiv = (u * dirs[knn]).sum(-1).mean(1)                       # (N,)

    # --- VarDir_i：邻居前进方向的离散度 = 1 − ||mean(d)||² （单位向量方差）---
    vdir = 1.0 - dirs[knn].mean(1).pow(2).sum(-1).clamp(0, 1)    # (N,)

    gate = lambda t: torch.sigmoid(t / temp)
    w_branch = gate(sdiv - s_thr) * gate(vdir - v_thr)
    w_conv = gate(-sdiv - s_thr) * gate(v_thr - vdir)
    return TopoContext(knn, arms, dirs, sdiv, vdir, w_branch, w_conv)


# ------------------------------------------------------------------ (a) 分支
def branch_loss(z, ctx, margin=0.2):
    """分支臂分离（计划书 §3.6(a) 的第二版 hinge），改成尺度无关的相对 margin。

    对每个被判为分支点的 i：取它 k 个邻居间的两两距离，
    要求「跨臂平均距离」至少比「同臂平均距离」大 margin × 平均距离。
    """
    knn, arms = ctx.knn, ctx.arms
    sub = z[knn]                                   # (N,k,d)
    Dsub = torch.cdist(sub, sub)                   # (N,k,k)
    a = arms[knn]                                  # (N,k)
    same = (a[:, :, None] == a[:, None, :]).float()
    eye = torch.eye(a.size(1), device=z.device)[None]
    mask_cross = (1 - same) * (1 - eye)
    mask_same = same * (1 - eye)
    nc = mask_cross.sum((1, 2))
    ns = mask_same.sum((1, 2))
    ok = (nc > 0) & (ns > 0)
    if not bool(ok.any()):
        return z.new_zeros(())
    mc = (Dsub * mask_cross).sum((1, 2)) / nc.clamp(min=1)
    ms = (Dsub * mask_same).sum((1, 2)) / ns.clamp(min=1)
    base = Dsub.mean((1, 2)) + 1e-8
    # ⚠️ 2026-10-31：原式 relu(margin − (mc−ms)/base) 是【无界】的。
    #    邻域一旦坍塌 base→0，而此时若 ms>>mc，(mc−ms)/base→−∞，
    #    于是 relu 的结果→+∞，和 cycle_loss 一起构成 NaN 的第二来源。
    #    把相对差 clamp 到 [−1,1]，语义（跨臂要比同臂远 margin）不变，值域落到 [0, margin+1]。
    rel = ((mc - ms) / base).clamp(-1.0, 1.0)
    loss_i = F.relu(margin - rel)                       # 有界
    w = ctx.w_branch * ok.float()
    return (w * loss_i).sum() / w.sum().clamp(min=1e-8)


# ------------------------------------------------------------------ (b) 汇聚
def converge_loss(z, ctx, floor=-0.35, eta=1.0):
    """汇聚点应「方向收敛」(VarDir 小) 且「向内」(−s_i 足够大)。"""
    w = ctx.w_conv
    if float(w.sum()) < 1e-8:
        return z.new_zeros(())
    term_var = (w * ctx.vdir).sum() / w.sum().clamp(min=1e-8)
    term_in = F.relu(floor - (-ctx.sdiv))
    term_in = (w * term_in).sum() / w.sum().clamp(min=1e-8)
    return term_var + eta * term_in


# ------------------------------------------------------------------ (c) 循环闭合
def cycle_loss(z, theta, kappa=1.5, gamma=1.0, eps=1e-2):
    """沿推断相位排序后的闭合约束 + 相位均匀性。

    gap/median_step 就是评测用的「循环闭合度」本身，这里把它做成可微损失：
      gap ≤ κ·median_step   →  首尾真的接上了
      steps 均匀            →  相位不塌陷、伪时间单调推进

    ⚠️ 2026-10-31 重大修正：原式 `relu(gap − κ·med)/med` 是【无界】的。
       一旦相位坍塌使相邻步长 med → 0，除以 med 会让损失和梯度直接爆炸，
       进而把整套参数打成 NaN。实测症状（diag_nan.py，seed=1）：
         · total 在拓扑权重 lam2 开始爬升的那一刻起从 1.429 单调涨到 2.411
         · 梯度范数同步从 0.07 涨到 0.245
         · 最终 epoch 2469 发散成 NaN
       修正：改用「平均两两距离」作为不可塌陷的全局尺度基准，分子分母同除，
       语义（gap ≤ κ·med）不变，但损失天然有界。
    """
    order = torch.argsort(theta.detach())
    Zs = z[order]
    if Zs.shape[0] < 3:
        return z.new_zeros(()), dict(gap=0.0, med=0.0, ratio=0.0)

    with torch.no_grad():
        # 【P2】平均两两距离的 O(N·d) 精确解，避免 O(N²) cdist：
        #   mean||z_i - z_j||² = 2·d/(d-1)·trace(cov(Zs))，其中 cov 是样本协方差。
        #   （对 ||·||² 而非 ||·||，量纲一致，作为尺度基准足够且与旧值同阶）
        Zsd = Zs.detach()
        n = Zsd.shape[0]
        mu = Zsd.mean(0)
        var = ((Zsd - mu) ** 2).mean()                       # 每维方差的平均
        mean_sq_dist = 2.0 * var * (n / (n - 1.0))           # ≈ 平均两两距离²
        scale = float(mean_sq_dist ** 0.5)
    scale = max(scale, eps)

    steps = (Zs[1:] - Zs[:-1]).norm(dim=-1) / scale    # 无量纲化
    if steps.numel() < 2:
        return z.new_zeros(()), dict(gap=0.0, med=0.0, ratio=0.0)
    gap = (Zs[0] - Zs[-1]).norm() / scale
    med = steps.median()

    l_close = F.relu(gap - kappa * med)                # 已无量纲，不再除以 med
    l_even = (steps.std() / (steps.mean() + eps)).clamp(0.0, 50.0)  # clamp 同时截断梯度
    stats = dict(gap=float(gap.detach()), med=float(med.detach()),
                 ratio=float((gap / (med + eps)).detach()))
    return l_close + gamma * l_even, stats


# ================================================================== 相位拓扑损失
# 【借鉴 SPAE（Yi et al. 2026, GPB）式 (4)】
#   SPAE 的目标里有 λ‖w^{NL}‖²，论文原话 "ensures the smoothness of the
#   learned latent manifold" —— 这是 SPAE 对环形隐变量唯一的显式约束：
#   相位必须沿数据流形光滑变化。
#
# 我的架构里缺的正是这个：θ 只是搭 ZINB 重建的便车，没有任何项直接管它
# （实测 fin_branch 里唯一约束相位的 cycle_loss 是关着的，且它约束的是 z 而非 θ）。
#
# 把 λ‖w^{NL}‖² 搬到 θ 上，需要两项相互对抗：
#   L_smooth   近邻细胞在圆上也要近邻      ← 对应 λ‖w^{NL}‖²（隐流形光滑）
#   L_entropy  相位的角度分布要铺满整个圆  ← 防止 L_smooth 把 θ 压成一个点
# 只有 L_smooth 时最优解是 θ≡常数（塌陷，相位彻底失效）；
# 只有 L_entropy 时 θ 均匀铺满但与数据无关；
# 两项相抗才能得到「沿流形单调推进、且绕满一圈」的相位。


@torch.no_grad()
def build_input_knn(X, k=15):
    """在【输入表达空间】建 kNN 图 —— 与潜空间无关，所以全程只算一次。

    为什么不复用 build_topo_context 里的 kNN：那张图是在「当前」潜空间上建的，
    训练初期潜空间还是随机的，图会跟着漂移，用它做平滑等于自己追自己。
    输入空间的图是固定的，平滑目标才是稳定的（这也是 SPAE 用权重范数而不是
    图拉普拉斯来间接达到同样效果的原因：它要的是对数据流形光滑）。
    """
    Xf = X.detach().flatten(1)
    if Xf.shape[0] > 4096:
        # 万级细胞：分块建图（结果与精确版一致），并剔除自身对角线。
        idx = _chunked_topk_knn(Xf, k=k + 1)
        idx = idx[:, 1:]                                   # 去掉自身的第 0 列
        return idx
    D = torch.cdist(Xf, Xf)
    D.fill_diagonal_(float('inf'))
    return D.topk(k, largest=False, dim=1).indices          # (N,k)


def phase_smooth_loss(theta, iknn):
    """相邻细胞（输入空间 kNN）在圆上也要相邻。值域 [0, 2]。"""
    return (1.0 - torch.cos(theta[iknn] - theta[:, None])).mean()


# ================================================================== 交替优化
# 【借鉴 SPAE 的交替优化：① 更新分段阈值（簇划分）；② 更新自编码器权重】
#   SPAE 靠它让「连续相位」与「离散状态」联合学习，而不是先降维再成环的两步范式。
#
#   本方法里两者是各说各的（§7.5 已证明）：θ 讲细胞周期，32 维 z 讲技术变异。
#   下面两个版本都试图让瓶颈 h 的几何与环形坐标说同一件事：
#     alt=1  环形一致性（温和）：θ 上相邻者在 h 上也相邻；θ 上远者被推开。
#            不引入硬划分，因此不会被「圆上离散化本身只有 ARI 0.185」这件事拖累。
#     alt=2  弧指派硬约束（SPAE 原方案）：用圆上 KMeans 的三指派当伪标签，
#            交叉熵约束 h 到对应质心。⚠️ 伪标签质量就是它的天花板。


@torch.no_grad()
def arc_labels_kcirc(theta, seed=0):
    """圆上 KMeans(k=3) 的弧指派（与 run_exp.py 的 ari_circle 完全同口径）。

    不用「最大角隙切分」：那条口径实测 ari_arc ≈ 0.005，比 KMeans 差两个量级，
    拿它当伪标签会把瓶颈带偏。
    """
    import numpy as _np
    from sklearn.cluster import KMeans
    th = theta.detach().cpu().numpy()
    c = _np.stack([_np.cos(th), _np.sin(th)], 1)
    lab = KMeans(n_clusters=3, n_init=10, random_state=seed).fit_predict(c)
    return torch.as_tensor(lab, dtype=torch.long, device=theta.device)


def cycle_consistency_loss(h, theta, margin=1.0, n_pos=8, n_neg=32):
    """让瓶颈几何与环形坐标一致（alt=1）。

    h     (N,db) 瓶颈表示（KMeans 真正跑在它上面）
    theta (N,)   相位
    返回  拉近距离 + hinge 推远，两项都用 h 的平均两两距离无量纲化。
    """
    N = h.shape[0]
    dev = h.device
    with torch.no_grad():
        scale = float(torch.cdist(h.detach(), h.detach()).mean()) + 1e-6
    # 圆上的角距离 ∈ [0, π]
    dth = torch.remainder(theta[:, None] - theta[None, :] + math.pi,
                          2 * math.pi) - math.pi
    dth = dth.abs().masked_fill(
        torch.eye(N, dtype=torch.bool, device=dev), float('inf'))
    D = torch.cdist(h, h) / scale                       # 无量纲
    pos = dth.topk(min(n_pos, N - 1), largest=False, dim=1).indices
    l_pos = D.gather(1, pos).mean()
    neg = dth.topk(min(n_neg, N - 1), largest=True, dim=1).indices
    l_neg = F.relu(margin - D.gather(1, neg)).mean()    # 有界
    return l_pos + l_neg


def arc_dec_loss(h, theta, mu, tau=1.0, seed=0):
    """弧指派硬约束（alt=2）：把圆上的三指派当伪标签，交叉熵约束 h 到质心。

    mu: (3, db) 由 Trainer 用 EMA 维护的质心（detach）。
    """
    a = arc_labels_kcirc(theta, seed=seed)
    D2 = torch.cdist(h, mu) ** 2
    return F.cross_entropy(-D2 / (2.0 * tau * tau), a)


def update_arc_centroids(h, theta, mu_old, seed=0, ema=0.9):
    """交替优化的第 ① 步：按弧指派更新质心（EMA，detach）。"""
    a = arc_labels_kcirc(theta, seed=seed)
    new = torch.zeros_like(mu_old)
    cnt = torch.zeros(mu_old.shape[0], device=h.device)
    new = new.index_add_(0, a, h.detach())
    cnt = cnt.index_add_(0, a, torch.ones(h.shape[0], device=h.device))
    new = new / cnt.clamp(min=1.0).unsqueeze(1)
    if mu_old.sum().abs() < 1e-12:         # 首次直接用当前均值
        return new
    return ema * mu_old + (1.0 - ema) * new


def phase_entropy_loss(theta, n_bin=24, kappa=8.0):
    """负的角度分布熵。最小化它 = 让 θ 均匀铺满圆周（防止塌陷）。

    用 von Mises 核软分箱，保证对 theta 可微（硬直方图不可微）。
    值域 [−log(1/n_bin), 0]；均匀分布时取到下界。
    """
    c = torch.linspace(-math.pi, math.pi, n_bin + 1,
                       device=theta.device)[:-1] + math.pi / n_bin
    A = torch.exp(kappa * torch.cos(theta[:, None] - c[None, :]))   # (N,n_bin)
    A = A / A.sum(1, keepdim=True)
    p = A.mean(0)                                                   # (n_bin,)
    return (p * torch.log(p + 1e-8)).sum()


def phase_follow_loss(h_src, theta, margin=1.0, n_pos=8, n_neg=32):
    """让相位 θ 去学瓶颈 h 的邻域结构（alt=3，alt=1 的反向版本）。

    【为什么需要反向版】
      alt=1 是「θ 上相邻者在 h 上也相邻」——目标由 θ 给出，梯度主要压在 h 上。
      实测 lam_alt=1.0 时 silhouette 0.178→0.546、rho_rot 0.338→0.555，
      即 h 被成功改造成 θ 的三段弧的忠实副本；但 θ 的三段弧本身只有
      ari_circle≈0.18，于是 ARI 从 0.536 掉到 0.145 —— 学生是对的，教材是错的。

      反向版把因果倒过来：邻域目标由【承载 KMeans 的那 34 维 h】给出
      （h 里有 32 维自由潜变量，那才是 ARI 0.56 的真正来源），
      梯度则主要压在 θ 上（h 只参与 no_grad 的选点）。
      这样 h 不被搬动 —— KMeans 应当保住；θ 则被迫与 h 说同一种语言，
      即把 §7.7 诊断出的「两个语言不通」这一环直接接上。

    h_src  (N,db) 瓶颈表示（提供邻域结构，detach）
    theta  (N,)   相位（被约束方，唯一需要梯度的一侧）
    """
    N = h_src.shape[0]
    dev = theta.device
    with torch.no_grad():
        D = torch.cdist(h_src.detach(), h_src.detach())
        D = D.masked_fill(torch.eye(N, dtype=torch.bool, device=dev), float('inf'))
        pos = D.topk(min(n_pos, N - 1), largest=False, dim=1).indices
        neg = D.topk(min(n_neg, N - 1), largest=True, dim=1).indices
    dth = torch.remainder(theta[:, None] - theta[None, :] + math.pi,
                          2 * math.pi) - math.pi
    dth = dth.abs()
    l_pos = dth.gather(1, pos).mean()                      # h 近 → θ 近
    l_neg = F.relu(margin - dth.gather(1, neg)).mean()     # h 远 → θ 撑开
    return l_pos + l_neg


# ------------------------------------------------------------------ 拓扑保持 (v2)
def direction_alignment_loss(z, ctx, kappa=1.0):
    """沿外部方向场对齐潜空间邻域位移（v2 拓扑正则，梯度稳定、有界）。

    对每个细胞 i 与其 kNN 邻居 j，方向场的 signed 步长 dt_ij = direction[j]-direction[i]
    （环形时已由调用方按角度回绕，经 ctx.delta_knn 传入）。要求潜空间位移沿 +dt 的
    "未来"邻居对齐：
        L = mean_i [ 1 - cos(angle(z_j - z_i, +d_ij)) ]
    平滑、值域 [0,2]、尺度无关，直接推动表征沿方向场单调推进，从而保留分支/汇聚/环
    的几何，不依赖会塌成 0 的脆角色门控。
    """
    knn = ctx.knn
    diff = z[knn] - z.unsqueeze(1)                     # (N,k,d)
    un = diff / (diff.norm(dim=-1, keepdim=True) + 1e-8)

    dk = getattr(ctx, 'delta_knn', None)
    if dk is None:
        dirs = ctx.dirs
        cos = (un * dirs[knn]).sum(-1)                 # (N,k)
        return (1.0 - cos).mean()

    future = (dk > 1e-6).float()
    if future.sum() < 1.0:
        future = torch.ones_like(future)
    sign = torch.where(dk > 0, 1.0, -1.0)
    dirs = ctx.dirs
    target = dirs[knn] * sign.unsqueeze(-1)
    cos = (un * target).sum(-1)
    loss_i = (1.0 - cos) * future
    return loss_i.sum() / future.sum().clamp(min=1.0)
