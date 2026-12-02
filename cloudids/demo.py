"""Small deterministic dataset for a quick end-to-end pipeline demonstration.

These generated observations are synthetic and are not the paper's benchmark data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def create_demo_csv(path: str, seed: int = 42, n_samples: int = 2400) -> None:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=18,
        n_informative=8,
        n_redundant=4,
        n_repeated=0,
        n_classes=4,
        n_clusters_per_class=1,
        weights=[0.68, 0.16, 0.10, 0.06],
        class_sep=1.0,
        flip_y=0.035,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(X, columns=[f"flow_feature_{i:02d}" for i in range(X.shape[1])])
    frame["protocol"] = rng.choice(["tcp", "udp", "icmp"], size=n_samples, p=[0.68, 0.28, 0.04])
    frame["service"] = rng.choice(["web", "dns", "ssh", "other"], size=n_samples)
    frame["label"] = np.asarray(["benign", "dos", "probe", "credential_attack"])[y]
    frame.to_csv(path, index=False)
