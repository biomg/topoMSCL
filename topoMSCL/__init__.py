# -*- coding: utf-8 -*-
"""toposc —— 方法一「面向复杂拓扑的鲁棒细胞表征学习」实现

必须在 import torch 之前加载 sklearn 的这两个模块 —— 见 csr_dataset.py 顶部注释。
因为 `from topoMSCL.xxx import ...` 会先执行本文件，所以守卫放在这里是【最可靠的位置】。
"""
import sklearn.neighbors  # noqa: F401
import sklearn.metrics.pairwise  # noqa: F401
import sklearn.cluster  # noqa: F401

__version__ = '0.1.0'
