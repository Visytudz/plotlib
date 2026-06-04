"""
plotlib.figures - Publication-quality plotting utilities
"""

from .scatter import ScatterPlot
from .raincloudA import RaincloudPlotA
from .raincloudB import RaincloudPlotB
from .colorbar import ColorBar
from .lollipop import LollipopPlot
from .dotplot import DotPlot
from .confusion import ConfusionMatrixPlot
from .heatmap import HeatmapPlot
from .utils import set_publication_style

__all__ = [
    ScatterPlot,
    RaincloudPlotA,
    RaincloudPlotB,
    ColorBar,
    LollipopPlot,
    DotPlot,
    ConfusionMatrixPlot,
    HeatmapPlot,
    set_publication_style,
]
