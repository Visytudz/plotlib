"""
plotlib.figures - Publication-quality plotting utilities
"""

from .scatter import ScatterPlot
from .raincloud import RaincloudPlot
from .colorbar import ColorBar
from .lollipop import LollipopPlot
from .utils import set_publication_style

__all__ = [
    ScatterPlot,
    RaincloudPlot,
    ColorBar,
    LollipopPlot,
    set_publication_style,
]
