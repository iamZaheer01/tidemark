"""Ironheart: is the drop between two heart scans real, or just noise?"""

from .conformal import drop_p_values, lower_quantile, min_calibration_size, upper_quantile
from .detector import CANT_TELL, DROP, NO_DROP, ChangeDetector
from .pairs import make_pairs, one_per_patient, split_patients
from .power import bootstrap_interval, detection_rate, smallest_trustworthy_drop

__version__ = "0.1.0"

__all__ = [
    "CANT_TELL",
    "DROP",
    "NO_DROP",
    "ChangeDetector",
    "bootstrap_interval",
    "detection_rate",
    "drop_p_values",
    "lower_quantile",
    "make_pairs",
    "min_calibration_size",
    "one_per_patient",
    "smallest_trustworthy_drop",
    "split_patients",
    "upper_quantile",
]
