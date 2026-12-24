"""topoMSCL reproducible protocol package (frozen 2026-12-16, tau=0.51).

Modules
-------
config      frozen constants, training arguments, seed/readout protocol
routing     label-free 4-branch routing rule
features    label-free `pc2_sil` computation from an expression matrix / h5ad
readout     per-seed KMeans ARI (`km`) and 10-seed consensus spectral clustering
stats       paired bootstrap CI, Wilcoxon/Holm, fixed-feature LOOCV
protocol    27-gold main table builder (no override / macrophage override)
p1          reference implementations of the P1-7/9/10 specs
provenance  SHA-256 manifests and run metadata
cli         command line interface (`python -m topoMSCL ...`)
"""

__version__ = "0.1.0"

from .config import (  # noqa: F401
    TAU,
    TAU_ROBUST,
    TAU_PLATEAU_GOLD,
    N_LARGE,
    N_SMALL,
    SEEDS,
    CONFIGS,
    BASE_TRAIN_ARGS,
)
from .routing import route_config, route_dataset, train_args_for  # noqa: F401
