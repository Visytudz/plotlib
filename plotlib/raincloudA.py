"""Raincloud plot - scatter + violin + boxplot combination."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict

from .base import BasePlot

# Default color palette for raincloud plots
DEFAULT_COLORS = ["#d36a87", "#ea9979", "#83b6b5", "#bcdfa7", "#a596ee"]


class RaincloudPlotA(BasePlot):
    """
    Raincloud plot combining scatter plot, half violin plot, and notched box plot.

    Examples
    --------
    Basic usage:
    >>> y_values = np.array([5.1, 5.3, 4.9, 7.2, 7.1, 6.9])
    >>> categories = np.array(['A', 'A', 'A', 'B', 'B', 'B'])
    >>> plot = RaincloudPlot(y_values, categories)
    >>> plot.show()

    With custom styling:
    >>> plot = (RaincloudPlot(y_values, categories, figsize=(12, 8))
    ...         .set_palette({'A': '#FF6B6B', 'B': '#4ECDC4'})
    ...         .set_style(point_size=60, alpha_points=0.9)
    ...         .set_axes(title='My Raincloud Plot', ylabel='Expression Level'))
    >>> plot.save('raincloud.svg')
    """

    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        figsize: tuple = (10, 8),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
    ):
        """
        Initialize RaincloudPlot.

        Parameters
        ----------
        data : ndarray
            1D or 2D numpy array of shape (N,) or (N, 1) containing y-values
        labels : ndarray
            1D numpy array of shape (N,) containing category labels for each data point
        figsize : tuple, default=(10, 8)
            Figure size (width, height)
        dpi : int, default=300
            Resolution
        ax : plt.Axes, optional
            Existing axes to plot on
        """
        # Initialize base class
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)

        # Validate and process data
        if not isinstance(data, np.ndarray):
            raise ValueError("data must be a numpy ndarray")
        if not isinstance(labels, np.ndarray):
            raise ValueError("labels must be a numpy ndarray")

        # Flatten data to 1D if needed
        if data.ndim == 2:
            if data.shape[1] != 1:
                raise ValueError("data must be 1D or 2D with shape (N, 1)")
            data = data.flatten()
        elif data.ndim != 1:
            raise ValueError("data must be 1D or 2D with shape (N, 1)")

        # Flatten labels to 1D if needed
        if labels.ndim == 2:
            if labels.shape[1] != 1:
                raise ValueError("labels must be 1D or 2D with shape (N, 1)")
            labels = labels.flatten()
        elif labels.ndim != 1:
            raise ValueError("labels must be 1D or 2D with shape (N, 1)")

        # Check lengths match
        if len(data) != len(labels):
            raise ValueError(
                f"data and labels must have same length, got {len(data)} and {len(labels)}"
            )

        self.data = data
        self.labels = labels
        self.unique_labels = np.unique(labels)
        self.n_groups = len(self.unique_labels)
        self.grouped_data = {
            label: data[labels == label] for label in self.unique_labels
        }

        # Style settings
        self._style = {
            "box_width": 0.15,
            "violin_width": 0.5,
            "point_size": 50,
            "alpha_points": 0.8,
            "alpha_violin": 0.35,
            "jitter_amount": 0.04,
            "point_offset": 0.25,
        }

        # Axes settings
        self._axes_settings = {
            "title": "Raincloud plots",
            "ylabel": "Value",
            "xlabel_fontsize": 20,
            "ylabel_fontsize": 20,
            "title_fontsize": 22,
            "ytick_fontsize": None,
            "xlabel_rotation": 0,
            "show_border": True,
            "border_width": 1,
            "show_grid": True,
        }

        # Color palette
        self.palette = None

    def set_palette(self, palette: Dict[str, str]) -> "RaincloudPlotA":
        """
        Set color palette for categories.

        Parameters
        ----------
        palette : dict
            Dictionary mapping category labels to colors

        Returns
        -------
        self : RaincloudPlot
            For method chaining
        """
        if not isinstance(palette, dict):
            raise ValueError("palette must be a dictionary mapping labels to colors")

        missing_labels = set(self.unique_labels) - set(palette.keys())
        if missing_labels:
            raise ValueError(f"palette missing colors for labels: {missing_labels}")

        self.palette = palette
        return self

    def set_style(
        self,
        box_width: Optional[float] = None,
        violin_width: Optional[float] = None,
        point_size: Optional[float] = None,
        alpha_points: Optional[float] = None,
        alpha_violin: Optional[float] = None,
        jitter_amount: Optional[float] = None,
        point_offset: Optional[float] = None,
    ) -> "RaincloudPlotA":
        """
        Configure plot style.

        Parameters
        ----------
        box_width : float, optional
            Width of the box plot
        violin_width : float, optional
            Width of the violin plot
        point_size : float, optional
            Size of scatter points
        alpha_points : float, optional
            Transparency of scatter points
        alpha_violin : float, optional
            Transparency of violin plot
        jitter_amount : float, optional
            Jitter amount for scatter points
        point_offset : float, optional
            Horizontal offset distance for scatter points from center

        Returns
        -------
        self : RaincloudPlot
            For method chaining
        """
        if box_width is not None:
            self._style["box_width"] = box_width
        if violin_width is not None:
            self._style["violin_width"] = violin_width
        if point_size is not None:
            self._style["point_size"] = point_size
        if alpha_points is not None:
            self._style["alpha_points"] = alpha_points
        if alpha_violin is not None:
            self._style["alpha_violin"] = alpha_violin
        if jitter_amount is not None:
            self._style["jitter_amount"] = jitter_amount
        if point_offset is not None:
            self._style["point_offset"] = point_offset
        return self

    def set_axes(
        self,
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        xlabel_fontsize: Optional[int] = None,
        ylabel_fontsize: Optional[int] = None,
        title_fontsize: Optional[int] = None,
        ytick_fontsize: Optional[int] = None,
        xlabel_rotation: Optional[float] = None,
        show_border: Optional[bool] = None,
        border_width: Optional[float] = None,
        show_grid: Optional[bool] = None,
    ) -> "RaincloudPlotA":
        """
        Configure axes appearance.

        Parameters
        ----------
        title : str, optional
            Plot title
        ylabel : str, optional
            Y-axis label
        xlabel_fontsize : int, optional
            X-axis label font size
        ylabel_fontsize : int, optional
            Y-axis label font size
        title_fontsize : int, optional
            Title font size
        ytick_fontsize : int, optional
            Y-axis tick label font size
        xlabel_rotation : float, optional
            Rotation angle for x-axis labels in degrees
        show_border : bool, optional
            Whether to show plot border
        border_width : float, optional
            Width of the plot border lines
        show_grid : bool, optional
            Whether to show y-axis grid lines

        Returns
        -------
        self : RaincloudPlot
            For method chaining
        """
        if title is not None:
            self._axes_settings["title"] = title
        if ylabel is not None:
            self._axes_settings["ylabel"] = ylabel
        if xlabel_fontsize is not None:
            self._axes_settings["xlabel_fontsize"] = xlabel_fontsize
        if ylabel_fontsize is not None:
            self._axes_settings["ylabel_fontsize"] = ylabel_fontsize
        if title_fontsize is not None:
            self._axes_settings["title_fontsize"] = title_fontsize
        if ytick_fontsize is not None:
            self._axes_settings["ytick_fontsize"] = ytick_fontsize
        if xlabel_rotation is not None:
            self._axes_settings["xlabel_rotation"] = xlabel_rotation
        if show_border is not None:
            self._axes_settings["show_border"] = show_border
        if border_width is not None:
            self._axes_settings["border_width"] = border_width
        if show_grid is not None:
            self._axes_settings["show_grid"] = show_grid
        return self

    def plot(self, return_ax: bool = False) -> Optional[plt.Axes]:
        """
        Generate the raincloud plot.

        Parameters
        ----------
        return_ax : bool, default=False
            Whether to return the axes object

        Returns
        -------
        ax : plt.Axes or None
            Axes object if return_ax=True
        """
        # Create figure if needed
        self._create_figure()

        # Setup color palette
        if self.palette is None:
            default_colors = DEFAULT_COLORS * (self.n_groups // len(DEFAULT_COLORS) + 1)
            self.palette = {
                label: default_colors[i] for i, label in enumerate(self.unique_labels)
            }

        # Set positions on x-axis
        positions = np.arange(self.n_groups)

        # Plot each group
        for i, label in enumerate(self.unique_labels):
            group_data = self.grouped_data[label]
            color = self.palette[label]
            pos = positions[i]

            # 1. Draw notched box plot
            box_pos = pos - self._style["box_width"] / 100

            self.ax.boxplot(
                [group_data],
                positions=[box_pos],
                widths=self._style["box_width"],
                patch_artist=True,
                showfliers=False,
                notch=True,
                medianprops={"color": "black", "linewidth": 3},
                boxprops={"facecolor": color, "edgecolor": color, "linewidth": 3},
                whiskerprops={"color": color, "linewidth": 3},
                capprops={"color": color, "linewidth": 3},
            )

            # 2. Draw half violin plot (right side only)
            violin_pos = pos + self._style["box_width"] / 50

            violin = self.ax.violinplot(
                [group_data],
                positions=[violin_pos],
                widths=self._style["violin_width"],
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )

            # Modify violin to show only right half
            for pc in violin["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor(color)
                pc.set_alpha(self._style["alpha_violin"])

                vertices = pc.get_paths()[0].vertices
                vertices[:, 0] = np.where(
                    vertices[:, 0] > violin_pos, vertices[:, 0], violin_pos
                )

            # 3. Draw scatter plot (left side, with jitter)
            np.random.seed(42 + i)
            jitter = np.random.normal(0, self._style["jitter_amount"], len(group_data))
            x_points = pos - self._style["point_offset"] + jitter

            self.ax.scatter(
                x_points,
                group_data,
                color=color,
                alpha=self._style["alpha_points"],
                s=self._style["point_size"],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )

        # Configure axes
        self.ax.set_xticks(positions)
        self.ax.set_xticklabels(
            self.unique_labels,
            fontsize=self._axes_settings["xlabel_fontsize"],
            rotation=self._axes_settings["xlabel_rotation"],
            ha="right" if self._axes_settings["xlabel_rotation"] > 0 else "center",
        )
        self.ax.set_ylabel(
            self._axes_settings["ylabel"],
            fontsize=self._axes_settings["ylabel_fontsize"],
        )

        # Y-axis tick label size
        ytick_size = (
            self._axes_settings["ytick_fontsize"]
            if self._axes_settings["ytick_fontsize"] is not None
            else self._axes_settings["ylabel_fontsize"]
        )
        self.ax.tick_params(axis="y", labelsize=ytick_size)

        # Grid
        if self._axes_settings["show_grid"]:
            self.ax.grid(axis="y", linestyle="--", alpha=0.7)
            self.ax.set_axisbelow(True)

        # Border
        if self._axes_settings["show_border"]:
            for spine in ["top", "right", "bottom", "left"]:
                self.ax.spines[spine].set_visible(True)
                self.ax.spines[spine].set_linewidth(self._axes_settings["border_width"])
                self.ax.spines[spine].set_color("black")

        # Title
        self.ax.set_title(
            self._axes_settings["title"],
            pad=20,
            fontsize=self._axes_settings["title_fontsize"],
        )

        # Layout
        self._apply_tight_layout()

        if return_ax:
            return self.ax
