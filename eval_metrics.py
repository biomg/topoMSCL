# -*- coding: utf-8 -*-
"""§7 评测代码（对齐 SPAE / CCPE 口径）

7.1 七指标（分期）+ 置换对齐
    accuracy / precision / recall / fscore / RI / ARI / NMI
7.2 方法一自己的三个拓扑指标
    neighborhood_f1 / cycle_closure / pseudotime_rho

对原始片段的四处修正（都有实测依据）：
  1) 【会导致崩溃】scipy 1.8.1 的 spearmanr 结果只有 .correlation，没有 .statistic
     （.statistic 是 scipy 1.9+ 才加的）。pseudotime_rho 里做了兼容。
  2) align_and_score 用「accuracy 最大」挑置换，会略微抬高 accuracy；
     ARI/NMI 本身置换不变不受影响。论文里写明对齐方式即可。
  3) pseudotime_rho 的 flip 技巧：spearmanr(-t, s) == -spearmanr(t, s)（精确成立），
     所以 max(rho, -rho) 恒等于 |rho| —— 它不能"固定方向"，只是把符号丢掉。
     方向必须由 marker 基因确定，不能靠这个取最大值。代码里同时返回 signed 和 abs。
  4) 【会导致静默错误】neighborhood_f1 原本用 NearestNeighbors.kneighbors；
     在本机（torch 2.3.1 + sklearn 1.1.3 + 64 线程）上若 torch 先于 sklearn 加载，
     OpenMP argkmin 会写坏索引，使 neighborhood_f1(X, X) 只有 0.10（应为 1.0）。
     已改为 numpy 确定性实现 knn_indices()，并附 sklearn_knn_is_sane() 自检。
"""
import itertools
import numpy as np

# ⚠️【本机环境坑，必须在 torch 之前加载】见文件末尾 knn_indices 的说明。
# 放在这里可以让「先 import eval_metrics 再 import torch」的模块免疫；
# 若别处已经先 import 了 torch，则只能靠 knn_indices 的 numpy 实现兜底。
import sklearn.neighbors  # noqa: F401
import sklearn.metrics.pairwise  # noqa: F401

from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             accuracy_score, precision_recall_fscore_support)


# ---------------------------------------------------------------- 7.1 七指标
def _rand_index(a, b):
    """标准 Rand Index = (TP + TN) / C(n, 2)。a, b 为标签向量（如 1/2/3）。"""
    from scipy.special import comb
    from sklearn.metrics.cluster import contingency_matrix
    n = len(a)
    C = contingency_matrix(a, b)                 # 行 = 真实簇，列 = 预测簇
    tot = comb(n, 2)
    same = comb(C.ravel(), 2).sum()              # 同类且同簇的对数
    sa = comb(C.sum(axis=1), 2).sum()            # 真实同类的对数
    sb = comb(C.sum(axis=0), 2).sum()            # 预测同簇的对数
    return float((tot - sa - sb + 2 * same) / tot)


def _rand_index_bruteforce(a, b):
    """O(n^2) 暴力实现，仅用于单元测试对照。"""
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    tp = tn = 0
    for i in range(n):
        for j in range(i + 1, n):
            sa = (a[i] == a[j])
            sb = (b[i] == b[j])
            if sa and sb:
                tp += 1
            elif (not sa) and (not sb):
                tn += 1
    return (tp + tn) / (n * (n - 1) / 2)


def align_and_score(y_true, y_pred, classes=(1, 2, 3)):
    """聚类标签置换对齐（枚举 3! 种），再算七指标。默认标签为 1/2/3。

    注意：用 accuracy 挑置换会略微抬高 accuracy（选了最有利的对齐）；
    ARI / NMI / RI 置换不变，不受影响。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = list(classes)
    if len(classes) <= 8:
        best = None
        for pm in itertools.permutations(classes):
            m = {c: pm[i] for i, c in enumerate(classes)}
            yp = np.array([m[v] for v in y_pred])
            acc = accuracy_score(y_true, yp)
            if best is None or acc > best[0]:
                best = (acc, yp)
        acc, yp = best
    else:
        # ⚠️ 类别数 > 8 时 19! 的穷举会挂死（Paul15 有 19 类）。
        # 改用匈牙利算法在混淆矩阵上求最优一一对应 —— 与穷举在 3 类时等价。
        from scipy.optimize import linear_sum_assignment
        lt = np.unique(y_true)
        lp = np.unique(y_pred)
        cm = np.zeros((len(lt), len(lp)), dtype=np.int64)
        for i, t in enumerate(lt):
            sel = y_true == t
            for j, pr in enumerate(lp):
                cm[i, j] = int(np.sum(sel & (y_pred == pr)))
        ri_, ci_ = linear_sum_assignment(-cm)
        m = {lp[j]: lt[i] for i, j in zip(ri_, ci_)}
        yp = np.array([m.get(v, v) for v in y_pred])
        acc = accuracy_score(y_true, yp)
    p, r, f, _ = precision_recall_fscore_support(y_true, yp, average='macro',
                                                 zero_division=0)
    return dict(accuracy=float(acc), precision=float(p), recall=float(r),
                fscore=float(f), ri=_rand_index(y_true, yp),
                ari=float(adjusted_rand_score(y_true, yp)),
                nmi=float(normalized_mutual_info_score(y_true, yp)))


def mean_over_runs(scores_list):
    """10 次取均值（SPAE / CCPE 口径）。"""
    keys = scores_list[0].keys()
    return {k: float(np.mean([s[k] for s in scores_list])) for k in keys}


def std_over_runs(scores_list):
    keys = scores_list[0].keys()
    return {k: float(np.std([s[k] for s in scores_list])) for k in keys}


# ---------------------------------------------------------------- 7.2 拓扑指标
def knn_indices(X, k):
    """确定性 kNN 索引（不含自身），返回 (n, k)。

    ⚠️【本机环境坑，实测复现】
    torch 2.3.1 自带 libgomp；若它【先于】sklearn 的 pairwise_distances_reduction
    扩展被加载，sklearn 里用 OpenMP prange 并行的 argkmin 会写坏结果。实测：

        import numpy, scanpy
        import torch                       # 先 torch
        from sklearn.neighbors import NearestNeighbors   # 后 sklearn
        NearestNeighbors(...).kneighbors(Xd)   ->  15 个邻居索引几乎全是 0，
                                                    两次调用结果还不一致
      而 OMP_NUM_THREADS=1 / threadpool_limits(1) / 先 import sklearn 均正常。

    本机 threadpoolctl 报告 64 线程，属于会被放大的高危配置。所以这里不用
    NearestNeighbors.kneighbors，改为：
      1) 距离用 Gram 技巧 (||x||^2 + ||y||^2 - 2 X@Y.T) 走 BLAS，不碰 OpenMP 代码；
      2) 排序用 np.argsort(kind='stable')，对并列距离的处理也是确定的。
    代价是 O(n^2) 内存；本数据 n=279/288 完全无所谓，n 上万时再换回 kd_tree。
    """
    X = np.asarray(X, dtype=np.float64)
    sq = np.einsum('ij,ij->i', X, X)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.maximum(D2, 0.0, out=D2)
    np.fill_diagonal(D2, np.inf)          # 排除自身（对重复行也成立）
    return np.argsort(D2, axis=1, kind='stable')[:, :k]


def sklearn_knn_is_sane(n=300, d=64, k=15, seed=0):
    """自检：当前进程里 sklearn 的 brute-force kNN 是否可信。

    必须显式 algorithm='brute'：默认 auto 在小数据上会选 kd_tree（单线程，不受影响），
    那样测不出问题。n/d 也要够大，否则 OpenMP 不会真的开多线程。

    返回 False 说明已被 torch 的 libgomp 破坏 —— 此时不要相信任何走
    sklearn pairwise_distances_reduction 的结果（kneighbors / kneighbors_graph /
    RadiusNeighbors / 依赖它的 KNN 图等）。
    用法：在 import torch 之后、正式跑之前调一次。
    """
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    Xd = np.ascontiguousarray(rng.normal(size=(n, d)))
    kw = dict(n_neighbors=k, algorithm='brute')
    R1 = NearestNeighbors(**kw).fit(Xd).kneighbors(Xd, return_distance=False)
    R2 = NearestNeighbors(**kw).fit(Xd).kneighbors(Xd, return_distance=False)
    ok = bool(np.array_equal(R1, R2))
    ok &= bool(np.all(R1[:, 0] == np.arange(n)))                       # 最近邻必须是自己
    ok &= bool(np.all([len(np.unique(r)) == k for r in R1]))           # 每行 k 个不同索引
    return ok


def neighborhood_f1(X_expr, Z, k=15):
    """表达空间 kNN vs 潜空间 kNN 的邻域保持 F1（越大越好，恒等映射 = 1.0）。"""
    A = knn_indices(X_expr, k)
    B = knn_indices(Z, k)
    inter = np.array([len(set(a) & set(b)) for a, b in zip(A, B)])
    return float(np.mean(2.0 * inter / (2.0 * k)))


def _cycle_parts(Z, theta):
    Z = np.asarray(Z, dtype=np.float64)
    order = np.argsort(np.asarray(theta))
    Zs = Z[order]
    step = float(np.median(np.linalg.norm(np.diff(Zs, axis=0), axis=1)))
    gap = float(np.linalg.norm(Zs[0] - Zs[-1]))
    return gap, step


def cycle_closure_ratio(Z, theta):
    """闭环闭合度 = 首尾距 / 相邻步长的中位数。

    标定（实测）：完美圆 -> 1.000（理想）；直线 -> >>1。
    这是物理意义最直观的版本：1.0 = 首尾间距恰好等于一个典型步长，即刚好接上。
    """
    gap, step = _cycle_parts(Z, theta)
    return float(gap / (step + 1e-12))


def cycle_closure(Z, theta):
    """原始片段的写法：1 - (首尾距 / 步长中位数)。

    ⚠️ 标定结果与注释相反：完美圆 -> 0.000（不是 1）；直线 -> 远小于 0。
       因为闭合良好的环首尾距【恰好等于】一个步长，比值=1，1-比值=0。
       想要"越接近 1 越闭合"，请用 cycle_closure_ratio()。
    """
    gap, step = _cycle_parts(Z, theta)
    return float(1.0 - gap / (step + 1e-12))


def _spearman(x, y):
    """scipy 版本兼容：1.9+ 用 .statistic，1.8.x 只有 .correlation。"""
    from scipy.stats import spearmanr
    res = spearmanr(x, y)
    if hasattr(res, 'statistic'):
        return float(res.statistic)
    if hasattr(res, 'correlation'):
        return float(res.correlation)
    return float(res[0])


def pseudotime_rho(theta, stage_code, flip=False):
    """伪时间与真实分期的 Spearman rho。flip=True 时对 theta 取负。"""
    theta = np.asarray(theta, dtype=np.float64)
    t = -theta if flip else theta
    return _spearman(t, np.asarray(stage_code))


def pseudotime_rho_oriented(theta, stage_code):
    """同时返回带符号的 rho 和 |rho|。

    ⚠️ 因为 spearmanr(-t, s) == -spearmanr(t, s) 精确成立，
       max(rho, rho_flipped) 恒等于 abs(rho)：它不能"固定方向"，只是丢掉符号。
       方向必须由 marker 基因（如 G2/M 的 Plk1 / Cdc20 / Cdk1 / Ccnb1）确定，
       不能靠取最大值得到。
    """
    rho = pseudotime_rho(theta, stage_code)
    rho_f = pseudotime_rho(theta, stage_code, flip=True)
    return dict(rho=float(rho), rho_flipped=float(rho_f),
                rho_abs=float(abs(rho)),
                flip_equals_negation=bool(np.isclose(rho_f, -rho)))
