"""GOES-R EUVS 1-minute irradiances as extra inputs for the 6-hour tree model.

The 6-hour model sees only the two GOES X-ray channels. EUVS measures the whole Sun in a few extreme- and far-ultraviolet
lines (He II 25.6 and 30.4 nm, Fe XV 28.4 nm, and four lines between 117 and 141 nm) and the Mg II index, every minute, from
the same satellites as the X-ray data. The probe ``scripts/data_options_check.py`` found that the transition-region lines rise
around M/X flares; whether they carry anything about the Sun BEFORE the X-ray flux moves, which is what a forecast needs,
is what this experiment tests.

This package is an EXPERIMENT: it is only used when ``scripts/gbm_6h.py --euvs`` is given, and the result is judged against the
live stack with a paired test (``scripts/compare_stacks.py``). Nothing here is read by the live forecast.
"""

from flarenet.euvs.features import (
    LINES,
    attach,
    cached_files,
    feature_names,
    load_satellite,
    minute_features,
    read_year,
)

__all__ = [
    "LINES", "attach", "cached_files", "feature_names", "load_satellite", "minute_features", "read_year",
]  # fmt: skip
