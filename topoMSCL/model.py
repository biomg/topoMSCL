# -*- coding: utf-8 -*-
"""模块 B/C：多尺度 1D-CNN 编码器 + ZINB 三头解码器 + 相位头

两种骨架：
  arch='conv'  计划书主方案：SK 多尺度卷积 → 逐级下采样 → FC → z
  arch='mlp'   DCA 式全连接基线（计划书 §10 坑 7 要求的 sanity check，也是「退化为 DCA」的消融项）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (SKConv1d, DownBlock, DeConvDecoder, len_after_pools)


# ------------------------------------------------------------------ 编码器
class ConvEncoder(nn.Module):
    def __init__(self, G, d=32, base=32, n_down=6, ch_max=128, dropout=0.1):
        super().__init__()
        self.stem_ch = base
        self.stem = SKConv1d(1, base)
        blocks, c = [], base
        for _ in range(n_down):
            cout = min(c * 2, ch_max)
            blocks.append(DownBlock(c, cout))
            c = cout
        self.blocks = nn.Sequential(*blocks)
        self.feat_ch = c
        self.feat_len = len_after_pools(G, n_down)
        flat = self.feat_ch * self.feat_len
        self.head = nn.Sequential(
            nn.Linear(flat, 256), nn.LayerNorm(256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, d))

    def forward(self, x):                      # x: (B,1,G)
        h = self.stem(x)
        h = self.blocks(h)                     # (B,C,L6)
        return self.head(h.flatten(1)), h      # (z, bottleneck feature map)


class MLPEncoder(nn.Module):
    """DCA 式 G-256-64-d 全连接编码器。返回 (z, None) 以便接口统一。"""

    def __init__(self, G, d=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(G, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, d))
        self.feat_ch = None
        self.feat_len = None

    def forward(self, x):
        return self.net(x.flatten(1)), None


# ------------------------------------------------------------------ ZINB 三头
class ZINBHead(nn.Module):
    """DCA/scVI 式参数化：
        mu    = softmax(·) * size_factor     ← 比 exp 稳定，初始化不会 inf（计划书 §3.4）
        theta = softplus(·) (+ eps)          ← clamp 到 [1e-4, 1e4] 防发散
        pi    = sigmoid(·)                   ← clamp 到 (1e-8, 1-1e-8)
    """

    def __init__(self, din, G, init_pi=0.0):
        super().__init__()
        self.mu = nn.Linear(din, G)
        self.theta = nn.Linear(din, G)
        self.pi = nn.Linear(din, G)
        nn.init.zeros_(self.pi.weight)
        nn.init.constant_(self.pi.bias, init_pi)

    def forward(self, h, sf, mu_logit=None):
        # mu_logit 由外部给出时（pw 模式的双支路解码器），不再走自己的 mu 层
        mu = torch.softmax(mu_logit if mu_logit is not None else self.mu(h),
                           dim=-1) * sf[:, None]
        mu = torch.clamp(mu, min=1e-8)
        theta = torch.clamp(F.softplus(self.theta(h)) + 1e-4, min=1e-4, max=1e4)
        pi = torch.clamp(torch.sigmoid(self.pi(h)), min=1e-8, max=1.0 - 1e-8)
        return mu, theta, pi


# ------------------------------------------------------------------ 相位头
class PhaseHead(nn.Module):
    """输出单位向量 [cosθ, sinθ]，θ ∈ (−π, π]。

    用单位向量而不是裸标量，天然保证 θ=0 与 θ=2π 重合 —— 这就是
    DeepCycle/SPAE 式「把 [cosθ,sinθ] 喂进解码器第一层」的闭合保证。
    """

    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 2)

    def forward(self, z):
        v = self.fc(z)
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
        theta = torch.atan2(v[:, 1], v[:, 0])
        return v, theta                      # (B,2), (B,)


class ProjectionHead(nn.Module):
    """对比学习投影头：FC(256)→ReLU→FC(128)，SimCLR 式。"""

    def __init__(self, d, hidden=256, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out))

    def forward(self, z):
        v = self.net(z)
        return F.normalize(v, dim=-1)


# ------------------------------------------------------------------ 总装
class TopoSC(nn.Module):
    """ZINB 自编码器 + 可选「环形瓶颈」。

    ⚠️【2026-10-31 修正：为什么需要 cyclic=True】
      旧版把 32 维自由潜变量 z 和 2 维相位向量拼起来喂解码器（cat[z, pv]）。
      实测 epoch=700 时 ARI(z) 已到 0.399，但【在单位圆 [cosθ,sinθ] 上聚类 ARI 恒为 ~0.02】
      —— 说明 z 有 32 维自由度后，解码器完全可以不依赖 pv 就重建好，相位头拿不到梯度，
      θ 承重力为 0，计划书 §3.6(c) 的闭合约束自然也就拉不住任何东西。

      Cyclum/SPAE 的关键恰恰是【让重建必须经由环形变量】：
        瓶颈 = concat( α·[cosθ, sinθ] , r )，其中线性残差 r 只有 d_lin 维（默认 6）。
      这样 αν 无法被旁路：整个瓶颈只有 2+d_lin 个单位正弦 degrees of freedom，
      细胞周期作为本数据集的最大变异源，只能（且最省容量地）落到 θ 上。
      α 为可学习尺度（Cyclum 同款），若训练中塌到 0 说明 Scientist 又被绕过了，需要干预。
    """

    def __init__(self, G, d=32, arch='conv', use_phase=True, use_deconv=True,
                 base=32, n_down=6, ch_max=128, dropout=0.1,
                 cyclic=False, d_lin=6, znorm='none', pv_scale=1.0,
                 loss='zinb', pw=0, d_pw=32, pw_spars=0.0, pw_bn=1,
                 pca_skip=0.0, pca_scale=1.0, svd_rank=0, svd_scale=0.25):
        super().__init__()
        self.G, self.d, self.arch = G, d, arch
        # 【PCA 机制借鉴】线性 PCA 锚点作为残差直连：让高方差谱系方向不被
        # 对比/拓扑目标整体改写。pca_scale 用全数据 RMS，保留 PCA 方差谱。
        self.pca_skip = float(pca_skip)
        self.pca_scale = float(pca_scale)
        self.svd_rank = int(svd_rank)
        self.svd_scale = float(svd_scale)
        self.use_phase = use_phase
        self.cyclic = cyclic
        self.pw = bool(pw)
        self.d_pw = d_pw
        self.pw_spars = float(pw_spars)
        self.pw_bn = int(pw_bn)
        self.d_lin = d_lin
        self.use_deconv = use_deconv
        # 【环形坐标在瓶颈里的权重】β=0 → 退化成纯 32 维自由潜变量（旧行为之外的极端）；
        # β→∞ → 退化成纯环形坐标（SPAE 的口径，它的表示就是相位本身）。
        # 用途：相位约束把 θ 修好之后，还要让这份信息真的进入 KMeans 的视野——
        #       单位圆在 34 维瓶颈里只占 2/34 的范数，KMeans 几乎用不上它。
        self.pv_scale = float(pv_scale)

        if arch == 'conv':
            self.enc = ConvEncoder(G, d, base=base, n_down=n_down,
                                   ch_max=ch_max, dropout=dropout)
            if use_deconv:
                self.dec = DeConvDecoder(self.enc.feat_ch, G, n_up=n_down)
        else:
            self.enc = MLPEncoder(G, d, dropout=dropout)
            use_deconv = False
            self.dec = None

        self.phase = PhaseHead(d) if use_phase else None

        if cyclic:
            # 【环形瓶颈】θ 是瓶颈的主要成分，不再是旁路读出
            self.fc_lin = nn.Linear(d, d_lin)
            self.alpha = nn.Parameter(torch.tensor(1.0))
            bot_dim = d_lin + (2 if use_phase else 0)
        elif self.pw:
            # 【SPAE 式解耦，对应 SPAE 式 (3)】
            #   xhat = V_circ @ [cosθ, sinθ]  +  V_pw @ r_pw
            # 两条支路显式可分离：周期支路只有 2 个自由度（一个角度），
            # 分段支路用「稀疏门控」建模偏离光滑环的离散状态。
            # 关键差异（相对 cyclic=1）：周期性方差与状态方差被强制走两条不同的路，
            # 而不是挤在同一个 Linear(8,G) 里互相抢容量。
            self.alpha = nn.Parameter(torch.tensor(1.0))
            self.pw_gate = nn.Sequential(
                nn.Linear(d, 64), nn.ReLU(inplace=True), nn.Linear(64, d_pw))
            self.pw_val = nn.Linear(d, d_pw)
            self.V_circ = nn.Linear(2, G, bias=False)
            self.V_pw = nn.Linear(d_pw, G, bias=False)
            # ⚠️ 2026-11-01 修正：SPAE 的无截距线性解码器成立的前提是【输入按基因
            #    z-score 过】—— 那样每列均值为 0，不需要截距。本项目喂进去的是
            #    文库归一化的计数（mu = softmax(logit)·sf），基因基线表达量必须由
            #    截距承担；否则这 34 维里要被拿去编码「每个基因的平均表达」，
            #    等于把 KMeans 需要的容量直接烧掉。
            self.b_dec = nn.Parameter(torch.zeros(G))
            bot_dim = d_pw + (2 if use_phase else 0)
        else:
            # 旧行为：z 自由，pv 追加在后面（保留作为「无环形先验」的消融对照）
            bot_dim = d + (2 if use_phase else 0)
        self.bot_dim = bot_dim
        # ⚠️ 2026-10-31：潜空间整体尺度【不可辨识】——ZINB 头只要把权重缩小就能等价
        #    补偿 z 放大，于是 AdamW 会让它缓慢漂移到溢出（实测 3000 步长仍会在
        #    ~1190 epoch 发散成 NaN，余弦衰减也没挡住）。LayerNorm 把瓶颈钉在
        #    单位尺度上，从根上消除这个退化自由度。
        self.znorm = znorm
        if znorm == 'layer':
            self.zn = nn.LayerNorm(bot_dim)

        self.zinb_head = ZINBHead(bot_dim, G)
        self.proj = ProjectionHead(bot_dim)
        # 【借鉴 SPAE / Cyclum】：它们的目标函数就是 MSE（对 z-score 后的数据），
        #   没有 ZINB/NB 计数似然 —— 属「线性自编码器 + 最小二乘」谱系。
        #   这里加一条等价的 MSE 通路，用来把「损失形式」这个变量单独隔离出来。
        #   pw 模式下不需要：双支路解码器本身就是 SPAE 式 (3) 的直接实现。
        self.mse_head = nn.Linear(bot_dim, G) if (loss == 'mse' and not self.pw) \
            else None

        # 【可学习低秩线性 SVD 分支】Maestro/operator-SVD 思路的最小原型：
        #   h <- h + U(V x_pca),  rank R = bottleneck; 初始化等价于尺度为 svd_scale
        #   的前 R 个 PCA 主方向残差锚点；U,V 端到端可学。默认 svd_rank=0 关闭。
        if self.svd_rank > 0:
            _din = int(G)
            _r = int(self.svd_rank)
            self.svd_V = nn.Linear(_din, _r, bias=False)
            self.svd_U = nn.Linear(_r, bot_dim, bias=False)
            with torch.no_grad():
                self.svd_V.weight.zero_()
                self.svd_U.weight.zero_()
                _rr = min(_r, _din, bot_dim)
                for _i in range(_rr):
                    self.svd_V.weight[_i, _i] = 1.0
                    self.svd_U.weight[_i, _i] = self.svd_scale

    def encode(self, x):
        """x: (B,1,G) 归一化后的表达 -> (z, feat)"""
        return self.enc(x)

    def pre_features(self, x):
        """【预瓶颈特征】瓶颈层之前的最后一个隐层表示。

        动机（2026-12-11 Paul15 消融）：瓶颈 + 重建负担把谱系信息挤掉了
        （ep120 消融 ARI 仅 .038、d64 仅 .119），说明低维瓶颈本身是信息瓶颈。
        这里给出 head 倒数第二层的宽表示：
          conv 架构：Linear(flat,256)→LN→ReLU 的 256 维输出（跳过最后的 d 维投影）
          MLP 架构：G-256-64 的 64 维 penultimate
        只用于评测/聚类（--eval_feat pre），不参与重建损失——重建仍走瓶颈，
        因此预瓶颈特征是「被重建任务组织过但未被压扁」的表示。
        """
        if self.arch == 'conv':
            _, feat = self.enc(x)
            return self.enc.head[:3](feat.flatten(1))
        else:
            return self.enc.net[:7](x.flatten(1))

    def forward(self, x, sf):
        z, feat = self.enc(x)
        if self.use_phase:
            pv, theta = self.phase(z)
        else:
            pv, theta = None, None

        mu_logit = None
        if self.cyclic:
            parts = []
            if pv is not None:
                parts.append(self.alpha * self.pv_scale * pv)
            parts.append(self.fc_lin(z))
            h = torch.cat(parts, dim=-1)      # 这就是真正的瓶颈：(2+d_lin) 维
        elif self.pw:
            # 稀疏门控：每个分段单元（每一列）只保留最大的 k 个细胞，其余置 0。
            # 这就是 SPAE 的 my_k_sparsity（k = sparsity * N）。
            # ⚠️ 注意 SPAE 的已知坑：k 与 batch size 强耦合，改 N 会改变稀疏强度。
            g = torch.sigmoid(self.pw_gate(z))
            if self.pw_spars > 0:
                k = max(1, int(round(self.pw_spars * g.shape[0])))
                if k < g.shape[0]:
                    thr = g.topk(k, dim=0).values.min(dim=0).values
                    g = torch.where(g >= thr[None, :], g, torch.zeros_like(g))
            r_pw = g * self.pw_val(z)                       # (N, d_pw)
            circ = self.alpha * self.pv_scale * pv
            mu_logit = (self.V_circ(circ) + self.V_pw(r_pw)
                        + self.b_dec[None, :])              # SPAE 式 (3) + 截距
            # 瓶颈构成：SPAE 里 z^p 只进解码器，表示/聚类用的是主编码。
            #   pw_bn=1（旧）：r_pw 进瓶颈 -> 稀疏再经 LayerNorm 被抹平成常数，几何崩。
            #   pw_bn=0（新）：z 进瓶颈，r_pw 只走 V_pw 吸非周期方差（SPAE 原义）。
            h = (torch.cat([circ, r_pw], dim=-1) if self.pw_bn
                 else torch.cat([circ, z], dim=-1))             # 瓶颈 = 环 2 维 + 分段
        else:
            h = torch.cat([z, self.pv_scale * pv], dim=-1) if pv is not None else z

        if self.znorm == 'layer':
            h = self.zn(h)
        elif self.znorm == 'unit':
            h = h / (h.norm(dim=-1, keepdim=True) + 1e-8) * (bot_dim ** 0.5)

        if self.pca_skip > 0:
            xv = x.flatten(1) / max(self.pca_scale, 1e-6)
            dsk = h.shape[1]
            if xv.shape[1] < dsk:
                xv = F.pad(xv, (0, dsk - xv.shape[1]))
            elif xv.shape[1] > dsk:
                xv = xv[:, :dsk]
            h = h + self.pca_skip * xv

        if self.svd_rank > 0:
            xv = x.flatten(1) / max(self.pca_scale, 1e-6)
            h = h + self.svd_U(self.svd_V(xv))

        mu, th, pi = self.zinb_head(h, sf, mu_logit=mu_logit)
        xhat = self.dec(feat) if (self.dec is not None and feat is not None) else None
        if self.mse_head is not None:
            xrec = self.mse_head(h)
        elif mu_logit is not None:
            xrec = mu_logit                 # pw 模式：双支路之和就是重建
        else:
            xrec = None
        return dict(z=h, theta=theta, pv=pv, mu=mu, theta_nb=th, pi=pi,
                    xhat=xhat, xrec=xrec,
                    alpha=float(self.alpha.detach())
                    if (self.cyclic or self.pw) else None)
