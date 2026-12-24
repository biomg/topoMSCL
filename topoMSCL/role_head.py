# -*- coding: utf-8 -*-
"""topoMSCL 监督式汇聚点（converge）判别头。

背景（见 2026-12-10 工作日志「converge 判别力专项」）：
- 分支点（branch）可由方向场的径向对齐量 sdiv 无监督地稳定检出（AUC≈0.82）。
- 汇聚点（converge）在表达空间里**没有**局部可识别的曲率/二阶几何信号——
  方向场曲率、流向散度、梯度模等无监督特征全部接近随机（AUC 0.30~0.45）。
- 但汇聚点判别**是可学习且高度可迁移的**：在冻结表征（PCA 或已训练的
  编码器输出）上用真值 role 训练一个 logistic 判别头，同配置 CV AUC≈0.95，
  且跨 sparsity/noise 配置泛化 AUC 稳定在 0.90~0.99。

因此本模块提供一个轻量、可复用的监督式汇聚点判别头：
  * ``ConvergeHead``  —— sklearn LogisticRegression 的薄封装，只依赖 numpy/sklearn，
                         不引入 torch，便于在仿真上预训练后离线迁移到真实数据。
  * ``fit_converge_head`` / ``predict_converge`` —— 面向「冻结嵌入 + role 真值」的
                         训练/推理接口。
  * ``calibrate_converge_threshold`` —— 把连续分数标定成二值汇聚点标签（可选）。

设计约定：
- 输入是**冻结表征** Z (N,d)：可以是 PCA 嵌入，也可以是不再更新梯度的编码器
  输出（推荐后者——在训练完成后的表征上拟合，判别力更强）。
- 标签 role：0=other, 1=branch, 2=converge（与 topobench 仿真一致）；二分类目标
  为 ``role == 2``。
- 迁移语义：在一个配置（或仿真）上 fit，得到的头可对另一配置/真实数据 predict。
  跨配置泛化已验证，故支持 ``fit`` 与 ``predict`` 分离。
"""
import numpy as np


class ConvergeHead:
    """监督式汇聚点判别头（Logistic，class_weight 平衡）。

    Parameters
    ----------
    C : float
        Logistic 正则强度倒数；默认 1.0 在跨配置实验中已足够稳定。
    max_iter : int
        求解器迭代上限。
    random_state : int
        复现种子。
    """

    def __init__(self, C=1.0, max_iter=2000, random_state=0, pos_label=2):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.pos_label = int(pos_label)
        self._clf = None
        self._classes_ = None
        self.fitted = False

    def fit(self, Z, role):
        """在冻结表征上拟合二分类器（目标：role == 2，即汇聚点）。

        Parameters
        ----------
        Z : (N,d) array_like
            冻结表征（PCA 或编码器输出）。
        role : (N,) array_like of int
            真值角色标签，0=other, 1=branch, 2=converge。
        """
        from sklearn.linear_model import LogisticRegression

        Z = np.asarray(Z, dtype=np.float32)
        role = np.asarray(role, dtype=int)
        if Z.ndim != 2:
            raise ValueError('Z must be 2-D, got shape %r' % (Z.shape,))
        if role.shape[0] != Z.shape[0]:
            raise ValueError('Z (%d) and role (%d) length mismatch'
                             % (Z.shape[0], role.shape[0]))
        y = (role == self.pos_label).astype(int)
        self._classes_ = np.array([0, 1], dtype=int)
        self._clf = LogisticRegression(
            C=self.C, max_iter=self.max_iter,
            class_weight='balanced', random_state=self.random_state)
        self._clf.fit(Z, y)
        self.fitted = True
        return self

    def predict_proba(self, Z):
        """返回汇聚点概率 P(role==2)，shape (N,)。"""
        if not self.fitted:
            raise RuntimeError('ConvergeHead not fitted; call .fit() first')
        Z = np.asarray(Z, dtype=np.float32)
        return self._clf.predict_proba(Z)[:, 1]

    def predict(self, Z, threshold=0.5):
        """按概率阈值输出二值汇聚点标签。"""
        return (self.predict_proba(Z) >= threshold).astype(int)

    def score(self, Z, role):
        """ROC-AUC（对 role==2 的二分类）。"""
        from sklearn.metrics import roc_auc_score
        y = (np.asarray(role, dtype=int) == self.pos_label).astype(int)
        return float(roc_auc_score(y, self.predict_proba(Z)))


def fit_converge_head(Z, role, C=1.0, max_iter=2000, random_state=0):
    """便捷接口：在冻结表征上训练汇聚点判别头。"""
    return ConvergeHead(C=C, max_iter=max_iter,
                        random_state=random_state).fit(Z, role)


def predict_converge(Z, role, C=1.0, max_iter=2000, random_state=0,
                     threshold=0.5):
    """端到端：fit 后立即对同一 Z 预测二值汇聚点标签（用于单数据集评估）。"""
    head = fit_converge_head(Z, role, C=C, max_iter=max_iter,
                             random_state=random_state)
    return head.predict(Z, threshold=threshold)


def calibrate_converge_threshold(proba, role, n_grid=201, pos_label=2):
    """把连续汇聚点概率标定成二值阈值，最大化 F1（针对 role==2）。

    Returns
    -------
    dict : {'threshold': float, 'f1': float, 'precision': float, 'recall': float}
    """
    from sklearn.metrics import f1_score
    proba = np.asarray(proba, dtype=float)
    y = (np.asarray(role, dtype=int) == pos_label).astype(int)
    lo, hi = float(proba.min()), float(proba.max())
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(lo, hi, n_grid):
        f = f1_score(y, (proba >= t).astype(int))
        if f > best_f:
            best_f, best_t = f, t
    pred = (proba >= best_t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return dict(threshold=float(best_t), f1=float(best_f),
                precision=float(precision), recall=float(recall))
