import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, Tuple, List, Union

from .base import BasePlot


class ColorBar(BasePlot):
    def __init__(
        self,
        colors: List[str],
        figsize: Tuple[float, float] = (1, 8),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
        orientation: str = "vertical",
    ):
        """
        Initialize color bar.

        Parameters
        ----------
        colors : list of str
            List of color names/codes
        figsize : tuple, default=(1, 8)
            Figure size (width, height)
        dpi : int, default=300
            Resolution
        ax : plt.Axes, optional
            Existing axes to plot on
        orientation : str, default='vertical'
            'vertical' or 'horizontal' orientation
        """
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)
        self.colors = colors
        self.n_blocks = len(colors)
        self.orientation = orientation

        # Style settings
        self._style = {
            "block_sizes": 1.0,
            "thickness": 1.0,
            "edge_color": None,
            "edge_width": 0,
        }

    def set_style(
        self,
        block_sizes: Optional[Union[float, List[float]]] = None,
        thickness: Optional[float] = None,
        edge_color: Optional[str] = None,
        edge_width: Optional[float] = None,
    ) -> "ColorBar":
        """
        Configure color bar style.

        Parameters
        ----------
        block_sizes : float or list of float, optional
            The size of each block along the stacking direction (Variable Side).
            - Vertical mode: This is the HEIGHT of each block.
            - Horizontal mode: This is the WIDTH of each block.
        thickness : float, optional
            The fixed thickness of the bar (Common Side).
            - Vertical mode: This is the WIDTH of the bar.
            - Horizontal mode: This is the HEIGHT of the bar.
        edge_color : str, optional
            Color for block edges.
        edge_width : float, optional
            Width of edges between blocks.

        Returns
        -------
        self : ColorBar
            For method chaining
        """
        if block_sizes is not None:
            self._style["block_sizes"] = block_sizes
        if thickness is not None:
            self._style["thickness"] = thickness
        if edge_color is not None:
            self._style["edge_color"] = edge_color
        if edge_width is not None:
            self._style["edge_width"] = edge_width
        return self

    def plot(self, return_ax: bool = False):
        """
        Generate the color bar using abstract dimensions (sizes and thickness).

        Parameters
        ----------
        return_ax : bool, default=False
            If True, return axes object.

        Returns
        -------
        plt.Axes or None
            Returns axes if return_ax=True.
        """
        # Setup axes
        if self.ax is None:
            self.fig, self.ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        else:
            self.fig = self.ax.get_figure()

        # Get style settings
        block_sizes = self._style["block_sizes"]
        thickness = self._style["thickness"]
        edge_color = self._style["edge_color"]
        edge_width = self._style["edge_width"]

        # 1. Standardize block_sizes to a list
        if isinstance(block_sizes, (int, float)):
            sizes = [float(block_sizes)] * self.n_blocks
        else:
            if len(block_sizes) != self.n_blocks:
                raise ValueError(
                    f"block_sizes list length ({len(block_sizes)}) "
                    f"must match colors length ({self.n_blocks})"
                )
            sizes = list(block_sizes)

        # 2. Map abstract dimensions to physical (x, y) dimensions based on orientation
        if self.orientation == "vertical":
            physical_heights = sizes
            physical_widths = [thickness] * self.n_blocks
            self.ax.set_xlim(0, thickness)
            self.ax.set_ylim(0, sum(sizes))

        elif self.orientation == "horizontal":
            physical_widths = sizes
            physical_heights = [thickness] * self.n_blocks
            self.ax.set_xlim(0, sum(sizes))
            self.ax.set_ylim(0, thickness)

        # 3. Draw using concrete physical dimensions
        self._draw_rectangles(
            self.colors, physical_widths, physical_heights, edge_color, edge_width
        )

        self.ax.set_aspect("equal")
        self.ax.axis("off")

        if self.tight_layout and self.fig:
            self.fig.tight_layout(pad=0)

        if return_ax:
            return self.ax

    def _draw_rectangles(
        self,
        colors: List[str],
        widths: List[float],
        heights: List[float],
        edge_color: Optional[str],
        edge_width: float,
    ):
        """Draw rectangles on the axes based on given widths and heights."""
        x_cursor = 0.0
        y_cursor = 0.0

        for color, w, h in zip(colors, widths, heights):
            rect = patches.Rectangle(
                (x_cursor, y_cursor),
                w,
                h,
                facecolor=color,
                edgecolor=edge_color if edge_color else "none",
                linewidth=edge_width,
            )
            self.ax.add_patch(rect)

            # Update cursors based on orientation
            if self.orientation == "vertical":
                y_cursor += h
            elif self.orientation == "horizontal":
                x_cursor += w
