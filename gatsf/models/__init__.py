"""GATSF models.

Public names:
- GATSFv8_1   : the GATSF model of the paper (FITS basis + data-driven cycle).
- LegacyGATSF : the GATSM predecessor backbone (NBM + featurewise TCN +
                additive attention), used for the head-to-head comparison.
"""

from ._base import BaseForecastModel
from ._gatsf import GATSF as LegacyGATSF
from ._gatsf_v8_1 import GATSFv8_1
from ._improvements import RevIN

__all__ = [
    "BaseForecastModel",
    "GATSFv8_1",
    "LegacyGATSF",
    "RevIN",
]
