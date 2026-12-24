# -*- coding: utf-8 -*-
"""方法一 —— E-MTAB-2805 上的训练与评测

用法示例：
  python -u run_exp.py --tag main --gene_order sorted --arch conv --seeds 0-9
  python -u run_exp.py --tag ab_no_contrast --contrast 0 --seeds 0-2
  python -u run_exp.py --tag ab_random --gene_order random --seeds 0-2

产出：results/<tag>/seed<k>.json  +  results/<tag>/summary.json
"""
import argparse
import json
import os
import sys
import time

# ⚠️ 导入顺序守卫：必须在 import torch 之前（详见 csr_dataset.py 顶部注释）
import sklearn.neighbors  # noqa: F401
import sklearn.metrics.pairwise  # noqa: F401
import sklearn.cluster  # noqa: F401

import numpy as np
import copy
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                           normalized_mutual_info_score)

from topoMSCL.model import TopoSC
from topoMSCL.train import Trainer, seed_all
from topoMSCL.losses import build_topo_context, gpu_kmeans, _chunked_topk_knn
from eval_metrics import (align_and_score, knn_indices, neighborhood_f1,
                          cycle_closure_ratio, pseudotime_rho)

DATA_DIR = os.environ.get('TOPOSC_DATA_DIR', '/data/data/toposc')
FILE_FMT = os.path.join(DATA_DIR, 'emtab2805_full288_%s.h5ad')

# v2 benchmark: explicit dataset file overrides the v1 E-MTAB-2805 template.
# This keeps all v1 results byte-for-byte reproducible when --data_file is absent.
DATA_FILE = os.environ.get('TOPOSC_DATA_FILE', '')


def load_data(a):
    path = a.data_file or DATA_FILE
    if not path:
        path = FILE_FMT % a.gene_order
    ad = sc.read_h5ad(path)
    # v1 compatibility: E-MTAB-2805 already stores sf. Simulators may not.
    if 'sf' not in ad.obs.columns:
        counts = dense(ad.layers['counts'] if 'counts' in ad.layers else ad.X)
        ad.obs['sf'] = np.asarray(counts.sum(1), dtype=np.float32)
    if 'stage_code' not in ad.obs.columns:
        key = a.label_key if a.label_key in ad.obs.columns else None
        if key is None:
            raise SystemExit('[FATAL] dataset needs obs.stage_code or --label_key')
        codes, _ = pd.factorize(ad.obs[key].astype(str))
        ad.obs['stage_code'] = codes.astype(np.int64) + 1
    return ad


def get_direction(ad, a, dev):
    """Return external direction field tensor, or None for v1 circular phase."""
    if a.direction_source == 'phase':
        return None
    key = a.direction_key
    if key not in ad.obs.columns:
        raise SystemExit('[FATAL] --direction_source %s needs obs.%s'
                         % (a.direction_source, key))
    v = np.asarray(ad.obs[key].to_numpy(), dtype=np.float32)
    return torch.as_tensor(v, dtype=torch.float32, device=dev)


def dense(m):
    return np.asarray(m.todense(), dtype=np.float32) if sparse.issparse(m) \
        else np.asarray(m, dtype=np.float32)


def parse_seeds(s):
    if '-' in s:
        a, b = s.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(',')]


def build_cfg(a):
    class C:
        pass
    c = C()
    for k, v in vars(a).items():
        setattr(c, k, v)
    return c


# ------------------------------------------------------------------ 圆上切分
def arc_labels_gaps(theta, k=3):
    """SPAE / Cyclum 口径：把圆周在【最大的 k 个角隙】处下刀，切成 k 段弧。

    与 KMeans 的区别：KMeans 在圆上分的是欧氏球状簇，会无视弧的连续性；
    弧切分强制三段首尾相接，正好对应 G1→S→G2M→G1 的闭环先验。
    """
    N = len(theta)
    pos = np.argsort(theta)
    seq = theta[pos]
    g = np.empty(N, dtype=np.float64)
    g[:-1] = np.diff(seq)
    g[-1] = seq[0] + 2 * np.pi - seq[-1]           # 跨 ±π 的回绕间隙
    cut = set(np.argsort(-g)[:k].tolist())
    lab = np.zeros(N, dtype=np.int64)
    cur = 0
    for i in range(N):
        if (i - 1) % N in cut:                     # 该点之前的那个间隙是切点
            cur += 1
        lab[pos[i]] = cur % k
    return lab


def _comb2(x):
    return x * (x - 1) / 2.0


def _ari_tables(T):
    """T: (M,3,3) 列联表 -> (M,) ARI。与 diag_phase.py 中已验证的实现一致。"""
    n = T.sum((1, 2))
    a = _comb2(T.sum(2)).sum(1)          # sum_弧 C(弧大小,2)
    b = _comb2(T.sum(1)).sum(1)          # sum_类 C(类大小,2)
    c = _comb2(T.reshape(len(T), 9)).sum(1)
    tot = _comb2(n)
    exp = a * b / np.maximum(tot, 1e-12)
    mx = 0.5 * (a + b)
    return (c - exp) / np.maximum(mx - exp, 1e-12)


def ari_arc_oracle(theta, y, stride=1):
    """穷举圆上所有三分弧切分，取 ARI 最大值 —— 监督式离散化的上界。

    【为什么必须单独报这一列】
      2026-11-01 核实 SPAE 官方仓库 pseudotime_to_label.R 的原文是
          MclustDA(SPAE_pseudotime$V1, groundtruth$Status)
          predict(SPAE_mclust_result, newdata = SPAE_mclust_result$data)
      即【用真实标签拟合 + 在同一批数据上回代】；这与论文正文所称
      "three-component Gaussian mixture model"（无监督）并不一致。
      在 1 维伪时间上 MclustDA 退化为「用两个阈值切三段」，阈值由标签决定，
      任何这样的切分都必然落进下面的穷举集合，故本函数是它的【上界】。

    【关键：必须处理跨 ±π 的回绕弧】
      按 θ 排序后取下标 0<=a<b<c<N：
        弧1 = [a,b)   弧2 = [b,c)   弧3 = [c,N) ∪ [0,a)   ← 第三段首尾相接
      少了合并那一步，就会漏掉所有跨 ±π 的切分，得到的是【伪上界】。

    用途：把「表示不行」与「离散化口径占了便宜」分开。
      无监督 KMeans ARI（主指标） vs 本上界（对标 SPAE 0.7798）
      两者之差 = 对方那 0.22 里有多大一块来自标签。
    """
    N = len(theta)
    pos = np.argsort(theta)
    yu = np.unique(y)
    ymap = {v: i for i, v in enumerate(yu)}          # 标签基址兜底
    ys = np.array([ymap[v] for v in y], dtype=np.int64)[pos]
    oh = np.zeros((N, 3))
    oh[np.arange(N), ys] = 1.0
    P = np.cumsum(oh, axis=0)                        # P[t] = 前 t 个里各类个数
    Tt = P[-1].copy()
    if N > 400:
        stride = max(stride, 2)
    # 【P2】ari_arc_oracle 是 O((N/stride)²) 穷举，n2500 时 156 万次迭代卡死评测。
    # 把「切分点数」上限约束在 ~128，让迭代降到 ~1.6 万次（精度损失可忽略，
    # 因为这是监督上界，stride 只决定切分点分辨率）。
    if N / stride > 128:
        stride = max(stride, int(N / 128))
    best = -1.0
    best_abc = None
    for b in range(stride, N - 1, stride):
        Pb = P[b]
        for c in range(b + stride, N, stride):
            Pc = P[c]
            ai = np.arange(0, b, stride)
            if len(ai) == 0:
                continue
            arc1 = Pb[None, :] - P[ai]               # [a,b)
            arc2 = np.repeat((Pc - Pb)[None, :], len(ai), 0)
            arc3 = (Tt - Pc)[None, :] + P[ai]        # [c,N) ∪ [0,a)
            T = np.stack([arc1, arc2, arc3], axis=1)
            ar = _ari_tables(T)
            kk = int(np.argmax(ar))
            v = float(ar[kk])
            if v > best:
                best = v
                best_abc = (ai[kk], b, c)
    # 最优指派下的 accuracy（在 6 种置换里取最大，与 ARI 口径一致）
    best_acc = 0.0
    if best_abc is not None:
        a0, b0, c0 = best_abc
        Ta = np.stack([P[b0] - P[a0], P[c0] - P[b0],
                       (Tt - P[c0]) + P[a0]], 0)
        for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2),
                  (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            s = Ta[0, p[0]] + Ta[1, p[1]] + Ta[2, p[2]]
            best_acc = max(best_acc, float(s) / N)
    return best, best_acc


# ------------------------------------------------------------------ 评测
# 【P2 第三阶段】evaluate 阶段的 GPU KMeans 包装：把 sklearn KMeans(n_init=20)
# 的 CPU 往返替换成 losses.gpu_kmeans（Lloyd + kmeans++，全程 GPU）。
# 22 类 × 32231 细胞时 sklearn n_init=20 要 ~20min，GPU 版降到秒级。
# 语义对齐：sklearn random_state=seed ↔ gpu_kmeans seed=seed；n_init 同为
# 「独立初始化取最优 inertia」的次数。返回 numpy 标签（与 sklearn 一致）。
def _km(P, n_clusters, seed, n_init=20):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Pt = torch.as_tensor(np.asarray(P, dtype=np.float32), device=dev)
    lab = gpu_kmeans(Pt, n_clusters=n_clusters, n_init=n_init, seed=seed)
    return lab.cpu().numpy()


# 【P2 第三阶段】GPU 版 neighborhood_f1：表达/潜空间的 kNN 都用分块 cdist 在
# GPU 上算（O(N·chunk)），替代 eval_metrics.knn_indices 的 O(N²) Gram + argsort。
# 后者在 N=32231 时是评测 20min 的真正元凶（实测单次 knn_indices 跑了几百分钟
# 未完成）。结果与精确 kNN 一致（分块 topk 全局归并，见 losses._chunked_topk_knn）。
def _neighborhood_f1_gpu(X_expr, Z, k=15, chunk=2048):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xt = torch.as_tensor(np.asarray(X_expr, dtype=np.float32), device=dev)
    Zt = torch.as_tensor(np.asarray(Z, dtype=np.float32), device=dev)
    A = _chunked_topk_knn(Xt, k=k + 1, chunk=chunk)[:, 1:].cpu().numpy()  # 去自身
    B = _chunked_topk_knn(Zt, k=k + 1, chunk=chunk)[:, 1:].cpu().numpy()
    inter = np.array([len(set(a) & set(b)) for a, b in zip(A, B)])
    return float(np.mean(2.0 * inter / (2.0 * k)))


def evaluate(adata, Z, theta, seed, topo=None):
    y = adata.obs['stage_code'].to_numpy()
    out = {}
    classes = tuple(np.unique(y))
    n_cls = len(classes)
    off = min(classes) if len(classes) else 1

    # (1) 七指标 —— 3 类时与 SPAE/Cyclum 完全同口径（KMeans + 最优 3 元置换）。
    # v2 仿真允许 4 类（trunk + 3 arms）；此处泛化类别数，保持 v1 路径不变。
    lab = _km(Z, n_cls if n_cls > 1 else 1, seed) + off
    out.update(align_and_score(y, lab, classes=classes))

    # (1b) 环形方法本来的聚类口径：直接在单位圆 [cosθ,sinθ] 上 KMeans。
    #      这条用于判断「θ 到底有没有承载生物学信息」——若低于 KMeans(z) 很多，
    #      就说明相位头被旁路了（见 model.py 里 cyclic 的注释）。
    if theta is not None:
        circ = np.stack([np.cos(theta), np.sin(theta)], 1)
        lc = _km(circ, n_cls, seed) + off
        out['ari_circle'] = float(align_and_score(y, lc, classes=classes)['ari'])
        out['acc_circle'] = float(align_and_score(y, lc, classes=classes)['accuracy'])
        if n_cls == 3:
            # SPAE/Cyclum 口径：圆上三分弧（只对三类数据定义）
            la = arc_labels_gaps(theta, 3) + 1
            out['ari_arc'] = float(align_and_score(y, la, classes=classes)['ari'])
            out['acc_arc'] = float(align_and_score(y, la, classes=classes)['accuracy'])
            # 【监督式离散化上界】与 SPAE 官方 MclustDA 口径可比
            _sa, _sacc = ari_arc_oracle(theta, y)
            out['ari_sup'] = float(_sa)
            out['acc_sup'] = float(_sacc)
        # 环集中度 R = |E[e^{iθ}]| ∈ [0,1]：
        #   R→1 表示相位塌成一段弧（没成环），R→0 表示均匀绕满圆周。
        #   【这是相位是否真的成环的第一诊断量】——d_cyc6 实测 R=0.853（塌陷）。
        R = float(np.abs(np.mean(np.exp(1j * theta))))
        out['circ_R'] = R
        out['circ_kappa'] = float(R * (2 - R * R) / max(1e-9, 1 - R * R))

    # (1c) 两个便宜的聚类协议诊断：z 的各维方差可能相差很大，KMeans 用欧氏距离会被
    #      高方差维主导；这两条用来区分「表示本身不好」还是「聚类被尺度带偏」。
    #      （GPU KMeans 后直接用顶层 _km，+off 偏移不影响 ARI，已省略）
    sd_ = Z.std(0)
    if np.all(sd_ > 0):
        out['ari_zstd'] = float(align_and_score(
            y, _km((Z - Z.mean(0)) / sd_, n_cls if n_cls > 1 else 1, seed) + off,
            classes=classes)['ari'])
    if Z.shape[1] > 2:
        Uc, Sc, Vc = np.linalg.svd(Z - Z.mean(0, keepdims=True), full_matrices=False)
        out['ari_zpc2'] = float(align_and_score(
            y, _km(Uc[:, :2] * Sc[:2], n_cls if n_cls > 1 else 1, seed) + off,
            classes=classes)['ari'])

    # (2) 伪时间 Spearman rho
    #     环形相位的【原点】与【方向】都不可辨识（数据集文档 §3.3），所以四种口径都报：
    #       rho        直接用推断相位（其符号取决于训练随机性）
    #       rho_abs    |rho|  —— 丢掉方向，最保守的下界
    #       rho_rot    在 3 种循环轮换 × 2 种方向里取最大（等价于对齐环上的原点，必须写明）
    rho = pseudotime_rho(theta, y) if theta is not None else float('nan')
    out['rho'] = rho
    out['rho_abs'] = abs(rho)
    # 【P0-B】潜空间 z 的测地距离 vs DPT 伪时间序的 Spearman：
    # 这是「两段式 + 排序头」的真正验收指标——衡量 z 是否单调还原伪时间。
    # 用最近 kNN 图的测地距离作为 z 上的「伪时间」读数，与 dpt 伪时间算 Spearman。
    _pt_key = None
    for _k in ('dpt_pseudotime', 'direction', 'pseudotime'):
        if _k in adata.obs.columns:
            _pt_key = _k; break
    if _pt_key is not None:
        from scipy.stats import spearmanr
        _pt = adata.obs[_pt_key].to_numpy()
        from topoMSCL.losses import build_input_knn
        # 【P2 第三阶段】rho_dpt 的 _adj 是 O(N²) bool 矩阵 + O(N²) shortest_path，
        # 万级数据（N>8000）会 OOM/卡死；这是可选诊断指标，超限直接置 nan 跳过。
        # 【P0-B 验收修复】shortest_path 原实现 indices=None = 全源最短路
        # O(N^2 log N)，15602 细胞即不可行（>8000 被跳过）。改为单源 Dijkstra：
        # 只从根细胞算一次，O(E log V)，万级数据 1s 内完成。
        if Z.shape[0] > 60000:
            out['rho_dpt'] = float('nan')
            out['rho_stage'] = float('nan')
            out['rho_dc2'] = float('nan')
        else:
            try:
                _iknn = build_input_knn(torch.as_tensor(Z, dtype=torch.float32), k=15)
                from scipy.sparse import csr_matrix
                from scipy.sparse.csgraph import shortest_path
                _n = Z.shape[0]
                _adj = np.zeros((_n, _n), dtype=bool)
                _rows = np.repeat(np.arange(_n), _iknn.shape[1])
                _cols = _iknn.numpy().reshape(-1)
                _adj[_rows, _cols] = True
                _adj = _adj | _adj.T
                _src = int(np.argmin(_pt))
                _dist = shortest_path(csr_matrix(_adj), method='D',
                                      unweighted=True, indices=[_src])[0]
                _d = np.asarray(_dist, dtype=np.float64).copy()
                _inf = np.isinf(_d)
                if _inf.any():
                    _d[_inf] = _d[~_inf].max() + 1.0
                out['rho_dpt'] = float(spearmanr(_d, _pt).correlation)
                if 'pseudotime' in adata.obs.columns and _pt_key != 'pseudotime':
                    _dc = adata.obs['pseudotime'].to_numpy().astype(np.float64)
                    out['rho_dc2'] = float(spearmanr(_d, _dc).correlation)
                else:
                    out['rho_dc2'] = float('nan')
                if 'epi_stage' in adata.obs.columns:
                    _stg = adata.obs['epi_stage'].to_numpy().astype(np.float64)
                    out['rho_stage'] = float(spearmanr(_d, _stg).correlation)
                else:
                    out['rho_stage'] = float('nan')
            except Exception as _e:
                print('    [warn] rho_dpt failed:', _e)
                out['rho_dpt'] = float('nan')
                out['rho_stage'] = float('nan')
                out['rho_dc2'] = float('nan')
    best = -2.0
    # rho_rot 只在 3 类（环形周期）数据上有定义；v2 仿真有 4 类，此时不外推
    if theta is not None and n_cls == 3:
        for pm in [(1, 2, 3), (2, 3, 1), (3, 1, 2)]:
            yr = np.array([pm[v - 1] for v in y])
            for sgn in (+1, -1):
                best = max(best, pseudotime_rho(sgn * theta, yr))
    out['rho_rot'] = best if theta is not None else float('nan')

    # (3) 拓扑指标
    Xe = dense(adata.X)
    # 【P2 第三阶段】万级数据下 neighborhood_f1 的 O(N²) kNN 与 silhouette 的
    # 全量 O(N²) 成对距离是评测慢的元凶，这里分别走 GPU 分块 kNN 与抽样 silhouette。
    out['nh_f1'] = _neighborhood_f1_gpu(Xe, Z, k=15)
    out['closure_ratio'] = cycle_closure_ratio(Z, theta) if theta is not None else float('nan')
    _sil_n = Z.shape[0]
    _sil_sample = min(_sil_n, 10000)
    out['silhouette'] = float(silhouette_score(
        Z, lab - 1, sample_size=_sil_sample, random_state=seed))

    # 【ARI 攻坚】branch_id 口径：用来源臂（branch_id）而非 cell_type 做聚类真值。
    #   converge 数据里 cell_type 的 'merged' 是三条臂汇聚段的混合体（类内半径 3.2，
    #   远超类间距离 1.7-3.1），ARI 0.24 是标签层面的伪天花板；branch_id 才是
    #   有生物意义的「轨迹来源臂」，PCA 基线 ARI 可达 0.768。这里报 branch_id 口径。
    if 'branch_id' in adata.obs.columns:
        br = adata.obs['branch_id'].to_numpy()
        n_br = len(np.unique(br))
        if n_br > 1:
            lab_br = _km(Z, n_br, seed)
            out['ari_branchid'] = float(adjusted_rand_score(br, lab_br))
            out['nmi_branchid'] = float(normalized_mutual_info_score(br, lab_br))
        else:
            out['ari_branchid'] = float('nan')
            out['nmi_branchid'] = float('nan')

    # (4) 被识别出的分支点 / 汇聚点数量（在这份纯闭环数据上应当接近 0）
    if topo is not None:
        out['n_branch'] = int((topo.w_branch > 0.5).sum())
        out['n_conv'] = int((topo.w_conv > 0.5).sum())
        out['sdiv_mean'] = float(topo.sdiv.mean())
        out['vdir_mean'] = float(topo.vdir.mean())
        if topo.div_score is not None:
            out['disp_mean'] = float(topo.div_score.mean())
            out['disp_max'] = float(topo.div_score.max())
        if topo.dir_std is not None:
            out['offset_mean'] = float(topo.dir_std.mean())
    return out


# ------------------------------------------------------------------ 主流程
def run_one(a, seed):
    seed_all(seed, deterministic=bool(a.deterministic))
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

    ad = load_data(a)
    # 【小样本 kNN 自适应】kNN 图的 k 固定为 15 时，N=60 的数据集上每个细胞的
    # 「邻居」占全部细胞的 25%（k=15/59），对比/拓扑损失的「邻居=正样本」把
    # 不同类别强行拉近（false-positive pairs）。规则：k = min(knn, max(5, N // knn_adapt))
    # 即邻居集不超过全数据的 1/knn_adapt；N>=15*knn_adapt 时保持原 k=15 不变。默认关闭。
    if int(getattr(a, 'knn_adapt', 0) or 0) > 0:
        a.knn = int(min(int(a.knn), max(5, int(ad.shape[0]) // int(a.knn_adapt))))
        print('    [knn_adapt] N=%d -> knn=%d' % (ad.shape[0], a.knn), flush=True)
    X = torch.tensor(dense(ad.X), device=dev).unsqueeze(1)      # (N,1,G)
    cnt = torch.tensor(dense(ad.layers['counts']), device=dev)  # (N,G)
    sf = torch.tensor(ad.obs['sf'].to_numpy(dtype=np.float32), device=dev)
    # 【两段式分工】（2026-12-11 Paul15 wave8）：--pca_input K>0 时编码器直接吃
    # PCA-K 特征（拟合在归一化全基因表达上，与 PCA 基线同口径），配合 --no_recon 1
    # 跳过 ZINB 重建 —— 让 PCA 的线性谱系可分性与 topoMSCL 的拓扑组织各干各的。
    pca_scale = 1.0
    _emb_file = getattr(a, 'emb_file', '') or ''
    if _emb_file:
        _ed = np.load(_emb_file, allow_pickle=True)
        Xin = np.asarray(_ed['X'] if hasattr(_ed, 'files') else _ed, dtype=np.float32)
        if Xin.ndim == 1:
            Xin = Xin[:, None]
        if Xin.shape[0] != ad.shape[0]:
            raise SystemExit('[FATAL] emb_file rows %d != adata %d' % (Xin.shape[0], ad.shape[0]))
        X = torch.tensor(Xin, device=dev, dtype=torch.float32).unsqueeze(1)
        pca_scale = float(np.sqrt(np.mean(Xin ** 2)))
        print('    [emb_input] %s -> %d dims, scale %.4f' % (os.path.basename(_emb_file), Xin.shape[1], pca_scale), flush=True)
    elif a.pca_input > 0:
        from sklearn.decomposition import PCA as _PCA
        _Xin_dense = dense(ad.X)
        _k = min(a.pca_input, _Xin_dense.shape[0] - 1, _Xin_dense.shape[1])
        # 【小样本输入维自适应】PCA32 输入在 N=60 时接近满秩（59 维里的 32 维），
        # 后 ~30 个主成分不含类别信号（见 mac_diag），MLP 会把这些噪声维摊开到 z 上。
        # 规则：输入维 = min(pca_input, max(8, N // pca_adapt))。默认关闭。
        if int(getattr(a, 'pca_adapt', 0) or 0) > 0:
            _k = int(min(_k, max(8, _Xin_dense.shape[0] // int(a.pca_adapt))))
            print('    [pca_adapt] N=%d -> pca_input=%d' % (_Xin_dense.shape[0], _k), flush=True)
        Xin = _PCA(_k, random_state=seed).fit_transform(_Xin_dense)
        X = torch.tensor(Xin, device=dev, dtype=torch.float32).unsqueeze(1)
        pca_scale = float(np.sqrt(np.mean(Xin ** 2)))
    N, G = X.shape[0], X.shape[2]

    model = TopoSC(G, d=a.d, arch=a.arch, use_phase=a.phase == 1,
                   use_deconv=(a.arch == 'conv') and a.deconv == 1,
                   base=a.base, n_down=a.n_down, ch_max=a.ch_max,
                   dropout=a.dropout,
                   cyclic=bool(a.cyclic), d_lin=a.d_lin,
                   znorm=a.znorm, pv_scale=a.pv_scale, loss=a.loss,
                   pw=a.pw, d_pw=a.d_pw, pw_spars=a.pw_spars, pw_bn=a.pw_bn,
                   pca_skip=a.pca_skip, pca_scale=pca_scale,
                   svd_rank=a.svd_rank, svd_scale=a.svd_scale).to(dev)

    cfg = build_cfg(a)
    cfg.seed = seed
    if float(getattr(a, 'lam_vspec', 0.0)) > 0:
        from sklearn.decomposition import PCA as _PCAv
        _Xd = dense(ad.X)
        _nc = min(int(a.d), _Xd.shape[0] - 1, _Xd.shape[1])
        _pm = _PCAv(_nc, random_state=seed).fit(_Xd)
        _vr = np.asarray(_pm.explained_variance_ratio_, dtype=np.float32)
        _vt = np.zeros(int(a.d), dtype=np.float32)
        _vt[:len(_vr)] = _vr
        if _vt.sum() <= 0:
            _vt[:] = 1.0
        _vt = _vt / _vt.sum()
        cfg.var_target = _vt
        print('    [vspec] target spectrum top3=%s' % np.round(_vt[:3], 4).tolist(), flush=True)
    else:
        cfg.var_target = None
    cfg.n_clusters = 0
    if (float(getattr(a, 'lam_cf', 0.0)) > 0 or float(getattr(a, 'lam_spread', 0.0)) > 0) and a.label_key in ad.obs.columns:
        cfg.n_clusters = int(len(np.unique(ad.obs[a.label_key].astype(str))))
        print('    [cf] n_clusters=%d' % cfg.n_clusters, flush=True)
    cfg.no_recon = bool(a.no_recon)
    cfg.aug_sigma = float(a.aug_sigma)
    cfg.aug_mask = float(a.aug_mask)
    cfg.direction = get_direction(ad, a, dev)
    # 弱监督标签（可选）
    cfg.sup_labels = None
    # 【P2 第三阶段修复】sup 标签不只是 lam_sup（SupCon）用，type_aware（类型感知
    # 负样本降权，走 _contrast 分块分支）也依赖 self.sup。原条件只判断 lam_sup，
    # 导致「--type_aware 0.5 --lam_sup 0」时 self.sup=None、type_aware 静默失效。
    if (a.lam_sup > 0 or a.type_aware > 0) and a.sup_key in ad.obs.columns:
        cfg.sup_labels = np.asarray(ad.obs[a.sup_key].to_numpy(), dtype=np.int64)
        print('[sup] %d/%d cells have weak labels (%d groups)'
              % (int((cfg.sup_labels >= 0).sum()), len(cfg.sup_labels),
                 len(np.unique(cfg.sup_labels[cfg.sup_labels >= 0]))), flush=True)
    # 【谱系感知重建掩码】（2026-12-11 Paul15）：用弱标签挑谱系标记基因，
    # 给它们的重建 NLL 加权 1+beta。动机：ZINB 重建被计数噪声主导，谱系方向
    # 是小方差信号；PCA 基线 0.387 vs AE 系 0.19-0.21 的差距就在重建目标上。
    # 做法：log1p 表达上按粗谱系做 Welch z 检验，每谱系取 top-k 上调基因并集。
    cfg.marker_genes = None
    if a.recon_beta > 0 and a.sup_key in ad.obs.columns:
        yw = np.asarray(ad.obs[a.sup_key].to_numpy(), dtype=np.int64)
        Xl = np.log1p(dense(ad.X))
        tops = []
        for cc in np.unique(yw[yw >= 0]):
            in_m = yw == cc
            out_m = ~in_m
            if in_m.sum() < 5:
                continue
            z = (Xl[in_m].mean(0) - Xl[out_m].mean(0)) / np.sqrt(
                Xl[in_m].var(0) / in_m.sum() + Xl[out_m].var(0) / out_m.sum() + 1e-9)
            tops.append(np.argsort(-z)[:a.mark_topk])
        if tops:
            cfg.marker_genes = np.unique(np.concatenate(tops))
            print('[marker] %d 谱系标记基因 (每谱系 top%d, beta=%.2f)'
                  % (len(cfg.marker_genes), a.mark_topk, a.recon_beta), flush=True)
    tr = Trainer(model, X, cnt, sf, cfg)

    t0 = time.time()
    diverged = 0
    try:
        best_sdiv, es_bad, best_state = -float('inf'), 0, None
        for ep in range(a.epochs):
            rec = tr.step(ep)
            if rec is None:          # 坏梯度被跳过的一步，不计
                continue
            if a.early_stop_sdiv and np.isfinite(rec.get('sdiv_abs', float('nan'))):
                cur = float(rec['sdiv_abs'])
                if cur > best_sdiv + a.es_min_delta:
                    best_sdiv, es_bad = cur, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    es_bad += 1
                    if es_bad >= a.es_patience and best_state is not None:
                        model.load_state_dict(best_state)
                        print('    [早停] ep %d, |sdiv| 最佳 %.4f, 连续 %d 步未改善'
                              % (ep, best_sdiv, es_bad), flush=True)
                        break
            if a.verbose and (ep % a.print_every == 0 or ep == a.epochs - 1):
                print('    ep %4d  total %.4f | zinb %.4f deconv %.4f con %.4f topo %.4f '
                      'phase %.4f alt %.4f | lam %.2f/%.2f | thmax %.1f'
                      % (ep, rec['total'], rec['zinb'], rec['deconv'], rec['contrast'],
                         rec['topo'], rec['phase'], rec['alt'], rec['lam1'],
                         rec['lam2'], rec['th_max']), flush=True)
    except FloatingPointError as e:
        diverged = 1
        print('    [发散] %s' % e, flush=True)

    model.eval()
    if getattr(a, 'pca_skip_eval', -1.0) >= 0 and getattr(model, 'pca_skip', 0.0) > 0:
        # 【PCA 正则消融】训练时保留线性锚点、评测时移除，检验"学进表示"而非"读出捷径"
        model.pca_skip = float(a.pca_skip_eval)
    with torch.no_grad():
        out = model(X, sf)
        Z = out['z'].cpu().numpy()
        theta = out['theta'].cpu().numpy() if a.phase == 1 else None
        if a.direction_source != 'phase' and cfg.direction is not None:
            from topoMSCL.context_v2 import build_topo_context_v2
            ctx = build_topo_context_v2(out['z'], cfg.direction, k=a.knn,
                                        n_arms=a.n_arms, seed=seed,
                                        s_thr=a.s_thr, v_thr=a.v_thr,
                                        circular=bool(a.circular_direction))
        else:
            ctx = build_topo_context(out['z'], out['theta'], k=a.knn, seed=seed) \
                if a.phase == 1 else None
        alpha = out.get('alpha', None)
        # 【预瓶颈特征】方向①：瓶颈前宽表示，用于 --eval_feat pre / --eval_pca
        Zp = None
        if getattr(a, 'eval_feat', 'z') != 'z' or getattr(a, 'eval_pca', 0) > 0:
            Zp = model.pre_features(X).cpu().numpy()

    # 评测用的表示（默认瓶颈，方向①可选预瓶颈宽特征）
    Z_eval = Z if getattr(a, 'eval_feat', 'z') == 'z' else Zp

    # 【落盘表示】288 细胞 × 34 维，几 KB 而已。
    #   之前每次想换离散化口径重新分析，都得重训 18 分钟 —— 血泪教训。
    if not diverged:
        os.makedirs('results/%s' % a.tag, exist_ok=True)
        np.savez_compressed('results/%s/seed%d_emb.npz' % (a.tag, seed),
                            Z=Z, Zp=Zp if Zp is not None else np.zeros(0),
                            theta=theta if theta is not None else np.zeros(0),
                            y=ad.obs['stage_code'].to_numpy(),
                            branch_id=(ad.obs['branch_id'].to_numpy()
                                       if 'branch_id' in ad.obs.columns
                                       else np.zeros(0)),
                            sdiv=ctx.sdiv.cpu().numpy() if ctx is not None else np.zeros(0),
                            vdir=ctx.vdir.cpu().numpy() if ctx is not None else np.zeros(0),
                            w_branch=ctx.w_branch.cpu().numpy() if ctx is not None else np.zeros(0),
                            w_conv=ctx.w_conv.cpu().numpy() if ctx is not None else np.zeros(0),
                            div_score=(ctx.div_score.cpu().numpy()
                                       if (ctx is not None and ctx.div_score is not None)
                                       else np.zeros(0)),
                            dir_std=(ctx.dir_std.cpu().numpy()
                                     if (ctx is not None and ctx.dir_std is not None)
                                     else np.zeros(0)))

    res = evaluate(ad, Z if Z_eval is None else Z_eval, theta, seed, ctx) \
        if not diverged else \
        {k: float('nan') for k in ['accuracy', 'precision', 'recall', 'fscore',
                                   'ri', 'nmi', 'ari', 'ari_circle', 'acc_circle',
                                   'ari_arc', 'acc_arc',
                                   'ari_sup', 'acc_sup',
                                   'rho', 'rho_abs', 'rho_rot', 'nh_f1',
                                   'closure_ratio', 'silhouette',
                                   'ari_branchid', 'nmi_branchid']}
    # 【方向③ AE+PCA 两阶段】预瓶颈宽特征先 PCA 压到 d 维再聚类：
    #   stage1 = AE 训练（重建组织表示），stage2 = 线性 PCA 读取 → KMeans。
    # 只取聚类相关键加 _pca 后缀（rho/nh 等不重复算）。
    if not diverged and getattr(a, 'eval_pca', 0) > 0 and Z_eval is not None:
        from sklearn.decomposition import PCA
        Zpca = PCA(a.eval_pca, random_state=seed).fit_transform(Z_eval)
        res_p = evaluate(ad, Zpca, None, seed, None)
        for k in ['ari', 'accuracy', 'nmi', 'ri', 'fscore', 'silhouette',
                  'ari_branchid', 'nmi_branchid']:
            if k in res_p:
                res['%s_pca' % k] = res_p[k]
        print('    [PCA两阶段] ari_pca %.3f (n=%d 维预瓶颈→PCA%d)'
              % (res.get('ari_pca', float('nan')), Z_eval.shape[1], a.eval_pca),
              flush=True)
    # 【输入基线】两段式模式下，直接对 PCA 输入做与主评测同口径的 KMeans
    #（n_cls = 类别数），得到同 run 内的「PCA 输入基线」对照（协议=KMeans19）。
    if not diverged and (getattr(a, 'pca_input', 0) > 0 or (getattr(a, 'emb_file', '') or '')):
        yv = ad.obs['stage_code'].to_numpy()
        cls_in = tuple(np.unique(yv))
        off_in = min(cls_in) if len(cls_in) else 1
        Pin = X.detach().cpu().numpy()
        Pin = Pin.reshape(Pin.shape[0], -1)
        lin = _km(Pin, len(cls_in), seed) + off_in
        sc_in = align_and_score(yv, lin, classes=cls_in)
        res['ari_input'] = float(sc_in['ari'])
        res['acc_input'] = float(sc_in['accuracy'])
        print('    [输入基线] %s 直接 KMeans: ari %.3f'
              % (('emb' if (getattr(a, 'emb_file', '') or '') else 'PCA%d' % a.pca_input), res['ari_input']), flush=True)

    # ---- topoMSCL 监督式汇聚点判别头（可选，仅当存在 role 真值列）----
    if a.role_head and not diverged and a.role_key in ad.obs.columns:
        try:
            from topoMSCL.role_head import (ConvergeHead,
                                          calibrate_converge_threshold)
            from sklearn.model_selection import StratifiedKFold
            from sklearn.metrics import roc_auc_score, f1_score
            role = ad.obs[a.role_key].to_numpy().astype(int)
            pos = int(getattr(a, 'role_pos', 2))
            yc = (role == pos).astype(int)
            if yc.sum() >= 5:
                skf = StratifiedKFold(n_splits=5, shuffle=True,
                                      random_state=seed)
                aucs, f1s = [], []
                for tr_idx, te_idx in skf.split(Z, yc):
                    h = ConvergeHead(random_state=seed, pos_label=pos).fit(Z[tr_idx], role[tr_idx])
                    p = h.predict_proba(Z[te_idx])
                    aucs.append(roc_auc_score(yc[te_idx], p))
                    f1s.append(f1_score(yc[te_idx], (p >= 0.5).astype(int)))
                res['conv_auc'] = float(np.mean(aucs))
                res['conv_auc_std'] = float(np.std(aucs))
                res['conv_f1'] = float(np.mean(f1s))
                # 全量概率上做一次阈值校准（信息性诊断，非 CV）
                hfull = ConvergeHead(random_state=seed, pos_label=pos).fit(Z, role)
                cal = calibrate_converge_threshold(hfull.predict_proba(Z), role, pos_label=pos)
                res['conv_thr'] = float(cal['threshold'])
                res['conv_f1_cal'] = float(cal['f1'])
            else:
                res['conv_auc'] = float('nan')
                res['conv_f1'] = float('nan')
        except Exception as e:
            print('    [role_head 跳过] %s' % e, flush=True)
            res['conv_auc'] = float('nan')
            res['conv_f1'] = float('nan')

    res['seed'] = seed
    res['tag'] = a.tag
    res['diverged'] = diverged
    res['seed'] = seed
    res['tag'] = a.tag
    res['sec'] = round(time.time() - t0, 1)
    res['n_params'] = int(sum(p.numel() for p in model.parameters()))
    if tr.hist:                       # 记录末轮各项损失，便于判断是欠拟合还是发散
        res['loss'] = {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in tr.hist[-1].items()}
    if tr.hist:
        res['bad_steps'] = int(tr.n_bad)
    if alpha is not None:
        res['alpha'] = float(alpha)          # 环形尺度 α：塌到 0 = 相位被绕过
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='exp')
    # v2 benchmark controls (v1 defaults preserve E-MTAB-2805 behavior)
    p.add_argument('--data_file', default='',
                   help='explicit h5ad path; overrides TOPOSC_DATA_DIR template')
    p.add_argument('--label_key', default='cell_type',
                   help='obs key used as stage_code when dataset has no stage_code')
    p.add_argument('--direction_source', default='phase',
                   choices=['phase', 'dpt', 'principal_curve', 'ground_truth'])
    p.add_argument('--direction_key', default='direction')
    p.add_argument('--circular_direction', type=int, default=0)
    p.add_argument('--n_arms', default='3', help="integer or 'auto'")
    p.add_argument('--gene_order', default='sorted',
                   choices=['sorted', 'random', 'vardesc',
                            'coexpr_hclust', 'coexpr_spectral'])
    p.add_argument('--arch', default='conv', choices=['conv', 'mlp'])
    p.add_argument('--seeds', default='0')
    p.add_argument('--device', default='cuda:0')

    p.add_argument('--d', type=int, default=32)
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--ch_max', type=int, default=128)
    p.add_argument('--n_down', type=int, default=6)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--deconv', type=int, default=1)
    p.add_argument('--phase', type=int, default=1)
    # ⚠️ 默认值 2026-11-01 由 1 改为 0。本项目全部发表级结果（fin_branch /
    #    tune_* / sp_*）都是在 cyclic=0（34 维自由瓶颈）下跑出来的；
    #    cyclic=1 会把它压成 2+d_lin 维环形瓶颈，且会【静默盖掉 --pw 支路】。
    p.add_argument('--cyclic', type=int, default=0,
                   help='环形瓶颈：解码器只能看到 concat(α·[cosθ,sinθ], r)。'
                        '默认 0 = 本项目主结果口径；置 1 会盖掉 --pw 支路')
    p.add_argument('--d_lin', type=int, default=6,
                   help='环形瓶颈里线性残差的维数（越小 → θ 越被迫承载变异）')
    # ⚠️ 默认值 2026-11-01 由 none 改为 layer。潜空间尺度不可辨识（§4.3），
    #    znorm=none 时 AdamW 会让 z 缓慢漂移到溢出 —— 实测 3000 步里有
    #    【1862/1949 步被判为坏梯度而跳过】（即真正生效的更新只剩 1138 步，
    #    不足总步数的 40%），ARI 与 rho 都不可信。全部发表级结果都是 layer。
    p.add_argument('--znorm', default='layer', choices=['none', 'layer', 'unit'],
                   help='瓶颈归一化：消除 z 尺度不可辨识导致的 NaN 发散。'
                        '默认 layer = 本项目主结果口径')
    p.add_argument('--loss', default='zinb', choices=['zinb', 'mse'],
                   help="重建损失形式。mse = SPAE/Cyclum 谱系（最小二乘），zinb = DCA/scVI 谱系")

    # ⚠️ 全批量训练下 epoch 数 == 梯度步数。实测 200~400 步【严重不足】
    #    （epoch 700 时 ARI 才爬到 0.40），所以默认拉到 3000 步。
    p.add_argument('--epochs', type=int, default=3000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--clip', type=float, default=5.0)
    p.add_argument('--sched', default='cosine', choices=['cosine', 'none'])
    p.add_argument('--min_lr_frac', type=float, default=0.01)
    # 课表：<1 视为「占总 epoch 的比例」，>=1 视为绝对 epoch 数
    p.add_argument('--stage_a', type=float, default=0.20)
    p.add_argument('--stage_b', type=float, default=0.45)
    p.add_argument('--stage_c', type=float, default=0.70)

    p.add_argument('--weighting', default='fixed', choices=['fixed', 'kendall'])
    p.add_argument('--l1', type=float, default=1.0)      # contrast
    p.add_argument('--l2', type=float, default=1.0)      # topo
    p.add_argument('--w_deconv', type=float, default=1.0)

    p.add_argument('--contrast', type=int, default=1)
    p.add_argument('--topo', type=int, default=1)
    p.add_argument('--branch', type=int, default=1)
    p.add_argument('--conv_loss', type=int, default=1)
    p.add_argument('--cycle', type=int, default=1)

    # 【借鉴 SPAE 式 (4) 的 λ‖w^{NL}‖²】相位专属约束，默认关闭以保持旧结果可复现
    p.add_argument('--phase_topo', type=int, default=0,
                   help='相位约束：输入 kNN 图上光滑 + 角度分布铺满圆周')
    p.add_argument('--lam_phase', type=float, default=1.0, help='相位损失总权重')
    p.add_argument('--lam_ps', type=float, default=1.0, help='光滑项权重')
    p.add_argument('--lam_pe', type=float, default=1.0, help='铺满项权重')
    p.add_argument('--pv_scale', type=float, default=1.0,
                   help='环形坐标进入瓶颈的权重：0=纯自由潜变量，越大越接近 SPAE 的纯相位表示')

    # 【SPAE 式解耦】两条显式可分离的子空间：周期支路(2 dof) + 稀疏门控分段支路
    p.add_argument('--pw', type=int, default=0,
                   help='分段支路：瓶颈换成 [环2维, 分段d_pw维]，解码走 SPAE 式(3)')
    p.add_argument('--d_pw', type=int, default=32, help='分段支路维数')
    p.add_argument('--pw_spars', type=float, default=0.0,
                   help='分段支路稀疏度：每个单元只保留 spars*N 个细胞（SPAE my_k_sparsity）。'
                        '默认 0=关闭硬掩码（旧崩因：稀疏再经 LayerNorm 被抹成常数维，'
                        'nn/med 0.56->0.20，ARI 0.565->0.013）')
    p.add_argument('--pw_bn', type=int, default=1,
                   help='1=分段进瓶颈(旧,会崩); 0=z 进瓶颈、分段只走解码器(SPAE 原义)')
    # 【SPAE 交替优化】让瓶颈 h 的几何与环形坐标说同一件事
    p.add_argument('--alt', type=int, default=0, choices=[0, 1, 2, 3],
                   help='0=关；1=环形一致性(θ 教 h)；2=弧指派硬约束(SPAE 原方案)；'
                        '3=相位跟随(h 教 θ，反向版)')
    p.add_argument('--lam_alt', type=float, default=1.0, help='交替优化损失权重')
    p.add_argument('--alt_margin', type=float, default=1.0, help='alt=1 的推开 margin')
    p.add_argument('--alt_tau', type=float, default=1.0, help='alt=2 的软指派温度')
    p.add_argument('--alt_every', type=int, default=10, help='alt=2 质心更新间隔')

    p.add_argument('--tau', type=float, default=0.2)
    p.add_argument('--hard_neg', type=float, default=2.0)
    p.add_argument('--neighbor_pos', type=int, default=1)
    p.add_argument('--knn', type=int, default=15)
    p.add_argument('--pca_adapt', type=int, default=0,
                 help='>0: pca_input = min(pca_input, max(8, N // pca_adapt)) 小样本输入维自适应；0 关闭')
    p.add_argument('--knn_adapt', type=int, default=0,
                 help='>0: k = min(knn, max(5, N // knn_adapt)) 小样本 kNN 自适应；0 关闭')
    p.add_argument('--knn_scales', default='',
                   help='多尺度邻居 k 列表，如 5,15,30；为空则只用 --knn')
    p.add_argument('--ctx_every', type=int, default=5)
    p.add_argument('--s_thr', type=float, default=0.30)
    p.add_argument('--v_thr', type=float, default=0.55)
    p.add_argument('--branch_margin', type=float, default=0.2)
    p.add_argument('--conv_floor', type=float, default=-0.35)
    p.add_argument('--cycle_kappa', type=float, default=1.5)
    # v2: topology-preserving direction-field alignment (the topology term that
    # actually carries a stable gradient on the external-direction path)
    p.add_argument('--early_stop_sdiv', type=int, default=0,
                   help='用 |sdiv| 做免标签早停并回滚最优模型')
    p.add_argument('--es_patience', type=int, default=50)
    p.add_argument('--es_min_delta', type=float, default=1e-4)
    p.add_argument('--lam_vicreg', type=float, default=0.0,
                   help='VICReg 方差-协方差抗塌缩正则权重')
    p.add_argument('--lam_local', type=float, default=0.0,
                   help='输入空间邻域距离保持正则权重')
    p.add_argument('--lam_global', type=float, default=0.0,
                   help='全局输入空间成对距离保持正则权重（线性几何锚点）')
    p.add_argument('--global_max_n', type=int, default=768,
                   help='全局几何损失最大采样细胞数')
    p.add_argument('--lam_sup', type=float, default=0.0,
                   help='弱监督对比(SupCon)权重；需 --sup_key 指向粗标签列')
    p.add_argument('--sup_key', default='weak_code',
                   help='obs 中的弱标签列（-1 表示无标签）')
    p.add_argument('--lam_nh', type=float, default=0.0,
                   help='邻域关系重建头权重（从 z 预测输入空间 kNN 邻居）')
    p.add_argument('--lam_vspec', type=float, default=0.0,
                   help='【簇结构先验①】方差谱保序约束：z 协方差特征值谱匹配输入 PCA 方差谱')
    p.add_argument('--lam_cf', type=float, default=0.0,
                   help='【簇结构先验②】Dink-Net 风格 cluster-friendly 损失（原型 DEC-KL + 原型分离）')
    p.add_argument('--cf_tau', type=float, default=0.5,
                   help='cluster-friendly soft assignment 温度')
    p.add_argument('--lam_spread', type=float, default=0.0,
                 help='THANOS 式簇内离散度先验（默认关）')
    p.add_argument('--spread_tau', type=float, default=1.0)
    p.add_argument('--spread_bal', type=float, default=0.1)
    p.add_argument('--vspec_k', type=int, default=0,
                 help='vspec 只约束前 k 个主成分（0=全部）')
    p.add_argument('--vspec_warm', type=int, default=0,
                 help='vspec 线性 warmup 的 epoch 数（0=无）')
    p.add_argument('--svd_rank', type=int, default=0,
                 help='可学习低秩线性 SVD 分支秩（0=关）')
    p.add_argument('--svd_scale', type=float, default=0.25)
    p.add_argument('--cf_sep', type=float, default=0.5,
                   help='cluster-friendly 原型分离项权重')
    p.add_argument('--directclr', type=int, default=0,
                   help='【ICML 2022 DirectCLR】>0 时移除投影头，直接在 z 的前 d 维子向量上做对比损失')
    # ---- 2026-12-11 Paul15 三方向 ----
    p.add_argument('--type_aware', type=float, default=0.0,
                   help='【方向②】类型感知负样本：同粗谱系对负样本权重乘 '
                        '(1-v)；1=完全移出负样本集，0=旧行为。需 --lam_sup '
                        '且 --sup_key 有标签')
    p.add_argument('--eval_feat', choices=['z', 'pre'], default='z',
                   help='【方向①】聚类/评测用表示：z=瓶颈（默认），'
                        'pre=瓶颈前宽表示（conv=256 维 / mlp=64 维）')
    # ---- 2026-12-11 wave8 两段式分工 ----
    p.add_argument('--pca_input', type=int, default=0,
                   help='【两段式】编码器输入改为 PCA-K 特征（0=原始表达）')
    p.add_argument('--emb_file', default='',
                   help='【外部嵌入输入】npy/npz(key X) N x D 零样本嵌入作为编码器输入（优先于 pca_input）')
    p.add_argument('--pca_skip', type=float, default=0.0,
                   help='【PCA 机制借鉴】把 PCA 输入按全数据 RMS 归一化后作为残差直连进瓶颈；'
                        '0=关闭，建议 0.25/0.5/1.0')
    p.add_argument('--pca_skip_eval', type=float, default=-1.0,
                   help='评测时残差强度；-1=与训练相同，0=只把 PCA 当训练正则、评测时移除')
    p.add_argument('--aug_sigma', type=float, default=0.2,
                   help='【wave9】高斯噪声增强强度（默认 0.2）')
    p.add_argument('--aug_mask', type=float, default=0.2,
                   help='【wave9】随机置零增强比例（默认 0.2）')
    p.add_argument('--lam_rank', type=float, default=0.0,
                   help='【P0-B】伪时间排序头权重（pairwise ranking，DPT 弱监督）')
    p.add_argument('--rank_k', type=int, default=16,
                   help='【P0-B】排序头每锚点采样的近/远端邻居数')
    p.add_argument('--neg_pool_size', type=int, default=0,
                   help='【P2】对比损失负样本池上限（0=全量，>0 时采样；万级细胞显存优化）')
    p.add_argument('--no_recon', type=int, default=0,
                   help='【两段式】1=跳过 ZINB 重建损失，只跑对比/拓扑头')
    p.add_argument('--recon_beta', type=float, default=0.0,
                   help='【B线】谱系感知重建掩码：标记基因重建 NLL 权重=1+beta')
    p.add_argument('--mark_topk', type=int, default=100,
                   help='每粗谱系取 top-k 上调基因（Welch z）并集为标记集')
    p.add_argument('--eval_pca', type=int, default=0,
                   help='【方向③】AE+PCA 两阶段：对评测表示再做 PCA(K) '
                        '→ KMeans，结果带 _pca 后缀并行落盘')
    p.add_argument('--lam_dir_align', type=float, default=1.0,
                   help='weight of the direction-field alignment loss (v2)')
    p.add_argument('--dir_align_kappa', type=float, default=1.0,
                   help='kappa for direction_alignment_loss (v2)')
    # v2: supervised converge-point discriminator (topoMSCL role_head).
    #     --role_head 1 会在训练完成后，用冻结表征 Z + 真值 role 训练一个
    #     logistic 汇聚点判别头（5 折 CV），把 converge AUC/F1 写入结果。
    #     仅当 ad.obs 里存在 role 列（topobench 仿真）时生效。
    p.add_argument('--role_head', type=int, default=0,
                   help='1=在冻结表征上跑监督式汇聚点判别头(5折CV)')
    p.add_argument('--role_pos', type=int, default=2,
                   help='role 中作为正类的值：converge=2, branch=1')
    p.add_argument('--role_key', default='role',
                   help='obs 键名，存 0=other/1=branch/2=converge 真值角色')
    p.add_argument('--verbose', type=int, default=1)
    p.add_argument('--print_every', type=int, default=100)
    p.add_argument('--deterministic', type=int, default=0)
    a = p.parse_args()

    # ⚠️ 2026-11-01 血泪：--cyclic 的默认值是 1，而 model.forward 里
    #    `if self.cyclic:` 排在 `elif self.pw:` 前面，所以 --pw 1 一旦与
    #    --cyclic 1 同时出现，分段支路会被【静默忽略】——我因此把整整 5 次
    #    3000 步训练跑废了（r_pw_v2 / s_base / s_pw_v2 / s_alt1_01 / s_alt1_003），
    #    还差点把「①分段支路把 rho 提到 0.700」当成结论写进报告。
    #    与其记住每次都要手打 --cyclic 0，不如让它在源头就响。
    if a.pw and a.cyclic:
        raise SystemExit(
            '[FATAL] --pw 1 与 --cyclic 1 冲突：forward 里 cyclic 分支优先，'
            'pw 分段支路会被静默忽略。请显式加 --cyclic 0。')
    if a.alt and a.cyclic:
        print('[WARN] --alt 与 --cyclic 1 同时开启：alt 损失会作用在 2+d_lin 维'
              '环形瓶颈上，而不是 34 维自由瓶颈上，与主结果不可比。')

    a.use_contrast = bool(a.contrast)
    a.use_topo = bool(a.topo)
    a.use_branch = bool(a.branch)
    a.use_conv = bool(a.conv_loss)
    a.use_cycle = bool(a.cycle)
    if not a.use_contrast:
        a.l1 = 0.0

    # 课表：<1 视为「占总 epoch 的比例」（默认），>=1 视为绝对 epoch 数
    for _k in ('stage_a', 'stage_b', 'stage_c'):
        v = getattr(a, _k)
        if v < 1.0:
            setattr(a, _k, max(1, int(round(v * a.epochs))))
        else:
            setattr(a, _k, int(v))

    os.makedirs('results/%s' % a.tag, exist_ok=True)
    seeds = parse_seeds(a.seeds)
    allres = []
    for s in seeds:
        print('[%s] seed %d' % (a.tag, s), flush=True)
        r = run_one(a, s)
        allres.append(r)
        # 坏梯度自检：跳过的步数一旦超过 5%，这次 run 的指标就不该采信。
        # 2026-11-01 实测 znorm=none 时会到 1862/3000（62%），等于只训了 1138 步。
        nb = int(r.get('bad_steps', 0) or 0)
        if nb > 0.05 * a.epochs:
            print('[WARN] %d/%d 步(%.0f%%)因坏梯度被跳过 —— 实际生效更新不足 %d 步，'
                  '本 run 的指标不可采信。常见原因：漏了 --znorm layer。'
                  % (nb, a.epochs, 100.0 * nb / a.epochs, a.epochs - nb),
                  flush=True)
        with open('results/%s/seed%d.json' % (a.tag, s), 'w') as f:
            json.dump(r, f, indent=2)
        print('    -> acc %.4f  ari %.4f  nmi %.4f  f1 %.4f  nh_f1 %.4f  rho_rot %.4f  cl %.2f  %.1fs'
              % (r['accuracy'], r['ari'], r['nmi'], r['fscore'], r['nh_f1'],
                 r['rho_rot'], r.get('closure_ratio', float('nan')), r['sec']),
              flush=True)

    keys = [k for k in allres[0] if isinstance(allres[0][k], (int, float))
            and k not in ('seed', 'n_params')]
    summ = {k: dict(mean=float(np.mean([r[k] for r in allres])),
                    std=float(np.std([r[k] for r in allres])),
                    min=float(np.min([r[k] for r in allres])),
                    max=float(np.max([r[k] for r in allres])))
            for k in keys}
    summ['n_seeds'] = len(allres)
    summ['cfg'] = {k: v for k, v in vars(a).items()}
    with open('results/%s/summary.json' % a.tag, 'w') as f:
        json.dump(summ, f, indent=2)
    print('\n=== %s  %d seeds 均值 ===' % (a.tag, len(allres)))
    for k in ['accuracy', 'precision', 'recall', 'fscore', 'ri', 'nmi', 'ari',
              'ari_zstd', 'ari_zpc2', 'ari_circle', 'acc_circle',
              'ari_arc', 'acc_arc', 'nh_f1',
              'ari_sup', 'acc_sup',
              'ari_branchid', 'nmi_branchid',
              'closure_ratio', 'rho', 'rho_abs', 'rho_rot', 'rho_dpt', 'rho_dc2', 'rho_stage', 'silhouette', 'alpha',
              'circ_R', 'circ_kappa', 'conv_auc', 'conv_f1', 'conv_f1_cal']:
        if k in summ:
            print('  %-14s %.4f ± %.4f   [%0.4f, %0.4f]'
                  % (k, summ[k]['mean'], summ[k]['std'], summ[k]['min'], summ[k]['max']))
    print('=== EXIT CODE: 0 ===')


if __name__ == '__main__':
    main()
