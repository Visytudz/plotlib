"""DotPlot - lightweight dot chart for secondary metrics."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, List, Tuple, Union

from .base import BasePlot


DEFAULT_COLOR = "#1f6faa"


class DotPlot(BasePlot):
    """
    Lightweight horizontal dot chart, designed to pair alongside a LollipopPlot.

    Shows a single dot per variable (optionally with error bars).
    When used as a companion panel, pass a shared axes via the ``ax``
    parameter so that y-positions align automatically.

    Examples
    --------
    Standalone:

    >>> plot = DotPlot(['A', 'B', 'C'], [0.8, 0.6, 0.9])
    >>> plot.show()

    Paired with LollipopPlot:

    >>> fig, (ax_l, ax_r) = plt.subplots(1, 2, sharey=True,
    ...     gridspec_kw={"width_ratios": [3, 1], "wspace": 0.05})
    >>> LollipopPlot(vars, vals, ax=ax_l).plot()
    >>> DotPlot(vars, vals2, ax=ax_r).plot()
    """

    def __init__(
        self,
        variables: List[str],
        values: Union[np.ndarray, List[float]],
        categories: Union[np.ndarray, List[str], None] = None,
        errors: Union[np.ndarray, List[float], None] = None,
        figsize: Tuple[float, float] = (3, 8),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
    ):
        """
        Initialize DotPlot.

        Parameters
        ----------
        variables : list of str
            Row labels (shared with left panel).
        values : array-like
            Numeric value for each variable.
        categories : array-like, optional
            Category per variable (determines color).
        errors : array-like, optional
            Symmetric error (± value) per variable.
        figsize : tuple, default=(3, 8)
            Figure size.
        dpi : int, default=300
            Resolution.
        ax : plt.Axes, optional
            Existing axes to plot on.
        """
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)

        self.variables = list(variables)
        self.values = np.asarray(values, dtype=float)
        self.n_items = len(self.variables)

        if len(self.values) != self.n_items:
            raise ValueError(
                f"variables length {self.n_items} != values length {len(self.values)}"
            )

        # Categories
        if categories is not None:
            self.categories = np.asarray(categories)
            if len(self.categories) != self.n_items:
                raise ValueError(
                    f"categories length {len(self.categories)} != variables length {self.n_items}"
                )
            self.unique_categories = list(dict.fromkeys(self.categories))
        else:
            self.categories = None
            self.unique_categories = None

        # Errors
        if errors is not None:
            self.errors = np.asarray(errors, dtype=float)
            if len(self.errors) != self.n_items:
                raise ValueError(
                    f"errors length {len(self.errors)} != variables length {self.n_items}"
                )
        else:
            self.errors = None

        self.palette = None

        # Style
        self._style = {
            "point_size": 80,
            "alpha": 1.0,
            "edgecolor": "white",
            "edge_linewidth": 0.8,
            "error_capsize": 3,
            "error_linewidth": 1.5,
            "error_color": None,
        }

        # Axes
        self._axes_settings = {
            "xlabel": "",
            "title": None,
            "axis_labelsize": 14,
            "title_size": 16,
            "xtick_labelsize": None,
            "xlim": None,
            "n_xticks": None,
            "show_yticks": False,
            "spine_linewidth": None,
            "show_top_right_spines": False,
            "xlabel_pad": None,
        }

        # Group settings
        self._group_settings = {
            "groups": None,
            "colors": None,
            "alpha": 0.15,
        }

    # ------------------------------------------------------------------
    # Chainable setters
    # ------------------------------------------------------------------

    def set_palette(self, palette: Dict[str, str]) -> "DotPlot":
        """
        Set color palette for categories.

        Parameters
        ----------
        palette : dict
            Dictionary mapping category labels to colors.

        Returns
        -------
        self : DotPlot
        """
        if not isinstance(palette, dict):
            raise ValueError("palette must be a dictionary mapping labels to colors")
        self.palette = palette
        return self

    def set_style(
        self,
        point_size: Optional[float] = None,
        alpha: Optional[float] = None,
        edgecolor: Optional[str] = None,
        edge_linewidth: Optional[float] = None,
        error_capsize: Optional[float] = None,
        error_linewidth: Optional[float] = None,
        error_color: Optional[str] = None,
    ) -> "DotPlot":
        """
        Configure dot and error bar style.

        Parameters
        ----------
        point_size : float, optional
            Dot size.
        alpha : float, optional
            Dot transparency.
        edgecolor : str, optional
            Dot edge color.
        edge_linewidth : float, optional
            Dot edge width.
        error_capsize : float, optional
            Error bar cap length.
        error_linewidth : float, optional
            Error bar line width.
        error_color : str, optional
            Error bar color. None follows category color.

        Returns
        -------
        self : DotPlot
        """
        if point_size is not None:
            self._style["point_size"] = point_size
        if alpha is not None:
            self._style["alpha"] = alpha
        if edgecolor is not None:
            self._style["edgecolor"] = edgecolor
        if edge_linewidth is not None:
            self._style["edge_linewidth"] = edge_linewidth
        if error_capsize is not None:
            self._style["error_capsize"] = error_capsize
        if error_linewidth is not None:
            self._style["error_linewidth"] = error_linewidth
        if error_color is not None:
            self._style["error_color"] = error_color
        return self

    def set_axes(
        self,
        xlabel: Optional[str] = None,
        title: Optional[str] = None,
        axis_labelsize: Optional[int] = None,
        title_size: Optional[int] = None,
        xtick_labelsize: Optional[int] = None,
        xlim: Optional[Tuple[float, float]] = None,
        n_xticks: Optional[int] = None,
        show_yticks: Optional[bool] = None,
        spine_linewidth: Optional[float] = None,
        show_top_right_spines: Optional[bool] = None,
        xlabel_pad: Optional[float] = None,
    ) -> "DotPlot":
        """
        Configure axes appearance.

        Parameters
        ----------
        xlabel : str, optional
            X-axis label.
        title : str, optional
            Plot title.
        axis_labelsize : int, optional
            Font size of axis labels.
        title_size : int, optional
            Font size of title.
        xtick_labelsize : int, optional
            Font size of x-axis tick labels.
        xlim : tuple, optional
            X-axis limits.
        n_xticks : int, optional
            Number of x-axis ticks.
        show_yticks : bool, optional
            Whether to show y-axis tick labels (default False for shared axes).
        spine_linewidth : float, optional
            Width of all visible spine lines.
        show_top_right_spines : bool, optional
            Whether to show top and right spines.
        xlabel_pad : float, optional
            Distance between xlabel and x-axis ticks.

        Returns
        -------
        self : DotPlot
        """
        if xlabel is not None:
            self._axes_settings["xlabel"] = xlabel
        if title is not None:
            self._axes_settings["title"] = title
        if axis_labelsize is not None:
            self._axes_settings["axis_labelsize"] = axis_labelsize
        if title_size is not None:
            self._axes_settings["title_size"] = title_size
        if xtick_labelsize is not None:
            self._axes_settings["xtick_labelsize"] = xtick_labelsize
        if xlim is not None:
            self._axes_settings["xlim"] = xlim
        if n_xticks is not None:
            self._axes_settings["n_xticks"] = n_xticks
        if show_yticks is not None:
            self._axes_settings["show_yticks"] = show_yticks
        if spine_linewidth is not None:
            self._axes_settings["spine_linewidth"] = spine_linewidth
        if show_top_right_spines is not None:
            self._axes_settings["show_top_right_spines"] = show_top_right_spines
        if xlabel_pad is not None:
            self._axes_settings["xlabel_pad"] = xlabel_pad
        return self

    def set_groups(
        self,
        groups: List[str],
        colors: Optional[Dict[str, str]] = None,
        alpha: Optional[float] = None,
    ) -> "DotPlot":
        """
        Configure background group bands.

        Parameters
        ----------
        groups : list of str
            Group label for each variable (same length as variables).
        colors : dict, optional
            Mapping group name -> background color.
        alpha : float, optional
            Transparency of background bands.

        Returns
        -------
        self : DotPlot
        """
        if len(groups) != self.n_items:
            raise ValueError(
                f"groups length {len(groups)} != variables length {self.n_items}"
            )
        self._group_settings["groups"] = list(groups)
        if colors is not None:
            self._group_settings["colors"] = colors
        if alpha is not None:
            self._group_settings["alpha"] = alpha
        return self

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, return_ax: bool = False) -> Optional[plt.Axes]:
        """
        Generate the dot plot.

        Parameters
        ----------
        return_ax : bool, default=False
            Whether to return the axes object.

        Returns
        -------
        ax : plt.Axes or None
        """
        self._create_figure()
        self._resolve_palette()

        # Y positions: top-to-bottom (matches LollipopPlot)
        self.y_positions = np.arange(self.n_items - 1, -1, -1, dtype=float)

        # X limits
        if self._axes_settings["xlim"] is not None:
            self.ax.set_xlim(self._axes_settings["xlim"])
        else:
            margin = max(self.values) * 0.15
            self.ax.set_xlim(min(self.values) - margin, max(self.values) + margin)

        self.ax.set_ylim(-0.5, self.n_items - 0.5)

        # Draw group backgrounds
        self._draw_group_backgrounds()

        # Draw dots and error bars
        self._draw_dots()

        # Configure axes
        self._configure_axes()

        # Layout
        self._apply_tight_layout()

        if return_ax:
            return self.ax

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_palette(self):
        """Build color list from categories or default."""
        if self.categories is None:
            self._color_list = [DEFAULT_COLOR] * self.n_items
            return

        if self.palette is None:
            from .lollipop import DEFAULT_COLORS
            colors = DEFAULT_COLORS * (len(self.unique_categories) // len(DEFAULT_COLORS) + 1)
            self.palette = {
                cat: colors[i] for i, cat in enumerate(self.unique_categories)
            }

        self._color_list = [self.palette[cat] for cat in self.categories]

    def _draw_group_backgrounds(self):
        """Draw background color bands for groups."""
        groups = self._group_settings["groups"]
        if groups is None:
            return

        colors = self._group_settings["colors"] or {}
        alpha = self._group_settings["alpha"]

        spans = []
        i = 0
        while i < len(groups):
            group_name = groups[i]
            start = i
            while i < len(groups) and groups[i] == group_name:
                i += 1
            spans.append((group_name, start, i - 1))

        for group_name, idx_start, idx_end in spans:
            y_top = self.y_positions[idx_start] + 0.5
            y_bottom = self.y_positions[idx_end] - 0.5
            color = colors.get(group_name, "#cccccc")

            self.ax.axhspan(
                y_bottom, y_top,
                facecolor=color,
                alpha=alpha,
                edgecolor="none",
                zorder=0,
            )

    def _draw_dots(self):
        """Draw dots and optional error bars."""
        for i in range(self.n_items):
            val = self.values[i]
            y = self.y_positions[i]
            color = self._color_list[i]

            # Error bar (draw first, behind dot)
            if self.errors is not None:
                err = self.errors[i]
                err_color = self._style["error_color"] or color
                err_lw = self._style["error_linewidth"]
                capsize = self._style["error_capsize"] / 100.0

                self.ax.plot(
                    [val - err, val + err], [y, y],
                    color=err_color,
                    linewidth=err_lw,
                    solid_capstyle="butt",
                    zorder=2,
                )
                for ex in [val - err, val + err]:
                    self.ax.plot(
                        [ex, ex], [y - capsize, y + capsize],
                        color=err_color,
                        linewidth=err_lw,
                        zorder=2,
                    )

            # Dot
            self.ax.scatter(
                [val], [y],
                s=self._style["point_size"],
                color=color,
                alpha=self._style["alpha"],
                edgecolor=self._style["edgecolor"],
                linewidth=self._style["edge_linewidth"],
                zorder=3,
            )

    def _configure_axes(self):
        """Configure axes appearance."""
        # Y-axis
        self.ax.set_yticks(self.y_positions)
        if self._axes_settings["show_yticks"]:
            self.ax.set_yticklabels(self.variables)
        else:
            # Use tick_params to hide labels without clearing shared y-axis
            self.ax.tick_params(axis="y", labelleft=False)
        self.ax.tick_params(axis="y", length=0)

        # X-axis
        xtick_size = (
            self._axes_settings["xtick_labelsize"]
            if self._axes_settings["xtick_labelsize"] is not None
            else self._axes_settings["axis_labelsize"]
        )
        self.ax.tick_params(axis="x", labelsize=xtick_size)

        if self._axes_settings["n_xticks"] is not None:
            import matplotlib.ticker as ticker
            self.ax.xaxis.set_major_locator(
                ticker.MaxNLocator(nbins=self._axes_settings["n_xticks"])
            )

        # X label
        xlabel_kwargs = {"fontsize": self._axes_settings["axis_labelsize"]}
        if self._axes_settings["xlabel_pad"] is not None:
            xlabel_kwargs["labelpad"] = self._axes_settings["xlabel_pad"]
        self.ax.set_xlabel(self._axes_settings["xlabel"], **xlabel_kwargs)

        # Title
        if self._axes_settings["title"] is not None:
            self.ax.set_title(
                self._axes_settings["title"],
                fontsize=self._axes_settings["title_size"],
                pad=15,
            )

        # Spines
        if not self._axes_settings["show_top_right_spines"]:
            self.ax.spines["top"].set_visible(False)
            self.ax.spines["right"].set_visible(False)

        if self._axes_settings["spine_linewidth"] is not None:
            for spine in self.ax.spines.values():
                if spine.get_visible():
                    spine.set_linewidth(self._axes_settings["spine_linewidth"])
