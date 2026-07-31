"""
Phase 5 - result objects that get passed around and rendered.

Table rows stay as DataFrames; pandas is the right carrier for 25k rows.
These are the fitted artifacts and the flags, where a named shape earns
its keep. eq=False because the fields hold numpy arrays.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True, eq=False)
class BandModel:
    """What 'normal' looks like for one machine, fitted on history only."""
    equipment_id: str
    n_rows: int
    fields: tuple
    lo: np.ndarray          # per-field Tukey lower fence
    hi: np.ndarray          # per-field Tukey upper fence
    median: np.ndarray
    ratio_lo: float         # fuel per engine hour
    ratio_hi: float
    ratio_median: float
    centre: Optional[np.ndarray] = None    # joint layer, None if too few rows
    inv_cov: Optional[np.ndarray] = None
    threshold: Optional[float] = None

    def has_joint(self):
        return self.centre is not None