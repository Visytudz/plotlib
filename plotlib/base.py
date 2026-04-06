"""Base class for all plot types."""

import matplotlib.pyplot as plt
from typing import Optional, Tuple
from abc import ABC, abstractmethod


class BasePlot(ABC):
    """
    Base class for publication-quality plots.

    Provides common functionality:
    - Figure/axes management
    - Saving functionality
    - Display functionality
    - Tight layout control
    """

    def __init__(
        self,
        figsize: Tuple[float, float] = (8, 6),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
    ):
        """
        Initialize base plot.

        Parameters
        ----------
        figsize : tuple, default=(8, 6)
            Figure size (width, height)
        dpi : int, default=300
            Resolution
        ax : plt.Axes, optional
            Existing axes to plot on
        """
        self.figsize = figsize
        self.dpi = dpi
        self.ax = ax
        self.fig = None
        self.tight_layout = True

    @abstractmethod
    def plot(self, return_ax: bool = False):
        """
        Generate the plot. Must be implemented by subclasses.

        Parameters
        ----------
        return_ax : bool, default=False
            Whether to return the axes object

        Returns
        -------
        ax : plt.Axes or None
            Axes object if return_ax=True
        """
        pass

    def show(self):
        """Display the plot."""
        if self.fig is None:
            self.plot()
        plt.show()

    def save(
        self,
        filepath: str,
        dpi: Optional[int] = None,
        bbox_inches: str = "tight",
        transparent: bool = False,
        **kwargs,
    ):
        """
        Save the plot to file.

        Parameters
        ----------
        filepath : str
            Output file path (supports .png, .pdf, .svg, .jpg, etc.)
        dpi : int, optional
            Resolution. If None, uses the figure's dpi
        bbox_inches : str, default='tight'
            Bounding box settings
        transparent : bool, default=False
            Whether to use transparent background
        **kwargs
            Additional arguments passed to plt.savefig
        """
        # Ensure plot is generated
        if self.fig is None:
            self.plot()

        # Use provided dpi or fall back to figure's dpi
        save_dpi = dpi if dpi is not None else self.dpi

        self.fig.savefig(
            filepath,
            dpi=save_dpi,
            bbox_inches=bbox_inches,
            transparent=transparent,
            **kwargs,
        )
        print(f"Figure saved to: {filepath}")

    def _create_figure(self):
        """Create figure and axes if not already provided."""
        if self.ax is None:
            self.fig, self.ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        else:
            self.fig = self.ax.figure

    def _apply_tight_layout(self):
        """Apply tight layout if enabled."""
        if self.tight_layout and self.fig is not None:
            self.fig.tight_layout()
