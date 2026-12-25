"""Magnetic-field summaries of SDO/HMI active-region patches (SHARP keywords) as extra inputs for the 6-hour tree model.

The 6-hour model sees only GOES X-ray flux, so it can say how active the Sun has been but not how magnetically stressed
the active regions are. SHARP keywords are space-weather summaries of the photospheric vector magnetic field of every
tracked region (total unsigned flux, free magnetic energy, current helicity, shear, R value, area). They are the
standard inputs of region-level flare forecasts in the literature.

This package is an EXPERIMENT: it is only used when ``scripts/gbm_6h.py --sharp`` is given, and the result is judged
against the live stack with a paired test (``scripts/compare_stacks.py``). Nothing here is read by the live forecast.
"""

from flarenet.sharp.features import attach, clean, compare_summaries, disk_summary, load_cache
from flarenet.sharp.fetch import KEYWORDS, SERIES, SERIES_NRT, download

__all__ = [
    "KEYWORDS", "SERIES", "SERIES_NRT", "attach", "clean", "compare_summaries", "disk_summary", "download",
    "load_cache",
]  # fmt: skip
