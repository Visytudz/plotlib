"""
plotlib.figures - Publication-quality plotting utilities
"""

from .scatter import ScatterPlot
from .raincloud import RaincloudPlot
from .colorbar import ColorBar
from .lollipop import LollipopPlot
from .dotplot import DotPlot
from .confusion_matrix import ConfusionMatrixPlot
from .heatmap import HeatmapPlot
from .utils import set_publication_style

__all__ = [
    ScatterPlot,
    RaincloudPlot,
    ColorBar,
    LollipopPlot,
    DotPlot,
    ConfusionMatrixPlot,
    HeatmapPlot,
    set_publication_style,
]
