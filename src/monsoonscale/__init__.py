"""MonsoonScale: deep-learning downscaling of Indian summer monsoon rainfall.

MonsoonScale maps daily ERA5 reanalysis predictors on a 1-degree grid to
0.25-degree daily rainfall over India, using IMD gridded rainfall
(Pai et al., 2014) as the high-resolution target. The network is a
re-implementation of Y-Net (Liu, Ganguly & Dy, 2020) configured as in
Chandel et al. (2025). See ``docs/methodology.md`` for the full description.
"""

from monsoonscale.config import load_config
from monsoonscale.models.ynet import YNet

__all__ = ["YNet", "load_config", "__version__"]
__version__ = "0.1.0"
