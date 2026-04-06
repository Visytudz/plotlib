"""Lollipop plot - horizontal lollipop chart for coefficient display."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Optional, Dict, List, Tuple, Union

from .base import BasePlot


# Default color palette
DEFAULT_COLORS = ["#1f6faa", "#7eb8da", "#e8956a"]


class LollipopPlot(BasePlot):
    """
    Horizontal lollipop chart for displaying coefficients or scores.

    Each variable is shown as a horizontal dashed line (stick) terminated
    by a circle (head) whose size encodes the value.  The numeric value is
    printed at the midpoint of the stick, *interrupting* the line so that
    the text sits in a clear gap.

    Optionally supports:
    - Categorical coloring via ``categories``
    - Grouped background bands via ``set_groups``
    - Size legend via ``set_size_legend``

    Examples
    --------
    Basic usage:

    >>> variables = ['A', 'B', 'C']
    >>> values = np.array([0.5, 0.3, 0.7])
    >>> plot = LollipopPlot(variables, values)
    >>> plot.show()

    With categories and groups:

    >>> categories = np.array(['X', 'X', 'Y'])
    >>> groups = ['G1', 'G1', 'G2']
    >>> plot = (LollipopPlot(variables, values, categories)
    ...         .set_palette({'X': '#1f6faa', 'Y': '#e8956a'})
    ...         .set_groups(groups, colors={'G1': '#cce5ff', 'G2': '#ffe0cc'})
    ...         .set_axes(xlabel='Coefficient', ylabel='Variable'))
    >>> plot.save('lollipop.png')
    """

    def __init__(
        self,
        variables: List[str],
        values: Union[np.ndarray, List[float]],
        categories: Union[np.ndarray, List[str], None] = None,
        errors: Union[np.ndarray, List[float], None] = None,
        figsize: Tuple[float, float] = (10, 8),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
    ):
        """
        Initialize LollipopPlot.

        Parameters
        ----------
        variables : list of str
            Names for each row (Y-axis labels).
        values : array-like
            Numeric value for each variable (X position and circle size).
        categories : array-like, optional
            Category label for each variable (determines color).
        errors : array-like, optional
            Symmetric error for each variable (± value).
        figsize : tuple, default=(10, 8)
            Figure size (width, height).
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

        # Categories (optional)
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

        # Errors (optional)
        if errors is not None:
            self.errors = np.asarray(errors, dtype=float)
            if len(self.errors) != self.n_items:
                raise ValueError(
                    f"errors length {len(self.errors)} != variables length {self.n_items}"
                )
        else:
            self.errors = None

        # Color palette
        self.palette = None

        # Style settings
        self._style = {
            "point_size_range": (50, 500),
            "line_width": 1.5,
            "line_style": "--",
            "line_alpha": 0.8,
            "annotation_fontsize": 10,
            "annotation_format": "{:.3g}",
            "annotation_gap_padding": 0.005,
            "edgecolor": "white",
            "edge_linewidth": 0.8,
            "point_alpha": 1.0,
            "error_capsize": 3,
            "error_linewidth": 1.5,
            "error_color": None,
        }

        # Axes settings
        self._axes_settings = {
            "xlabel": "Value",
            "ylabel": "",
            "title": None,
            "axis_labelsize": 14,
            "title_size": 16,
            "xtick_labelsize": None,
            "ytick_labelsize": None,
            "xlabel_pad": None,
            "ylabel_pad": None,
            "ytick_pad": 5,
            "ytick_fontweight": "normal",
            "show_top_right_spines": False,
            "spine_linewidth": None,
            "xlim": None,
            "n_xticks": None,
        }

        # Group settings
        self._group_settings = {
            "groups": None,
            "colors": None,
            "alpha": 0.15,
        }

        # Size legend settings
        self._size_legend_settings = {
            "show": False,
            "sizes": None,
            "title": None,
            "loc": "upper right",
            "bbox": None,
            "fontsize": 10,
            "labelspacing": 1.2,
        }

        # Category legend settings
        self._legend_settings = {
            "show": True,
            "loc": "center right",
            "bbox": None,
            "fontsize": 11,
            "frameon": False,
            "markerscale": 1.0,
        }

    # ------------------------------------------------------------------
    # Chainable setters
    # ------------------------------------------------------------------

    def set_palette(self, palette: Dict[str, str]) -> "LollipopPlot":
        """
        Set color palette for categories.

        Parameters
        ----------
        palette : dict
            Dictionary mapping category labels to colors.

        Returns
        -------
        self : LollipopPlot
            For method chaining.
        """
        if not isinstance(palette, dict):
            raise ValueError("palette must be a dictionary mapping labels to colors")
        self.palette = palette
        return self

    def set_style(
        self,
        point_size_range: Optional[Tuple[float, float]] = None,
        line_width: Optional[float] = None,
        line_style: Optional[str] = None,
        line_alpha: Optional[float] = None,
        annotation_fontsize: Optional[float] = None,
        annotation_format: Optional[str] = None,
        annotation_gap_padding: Optional[float] = None,
        edgecolor: Optional[str] = None,
        edge_linewidth: Optional[float] = None,
        point_alpha: Optional[float] = None,
        error_capsize: Optional[float] = None,
        error_linewidth: Optional[float] = None,
        error_color: Optional[str] = None,
    ) -> "LollipopPlot":
        """
        Configure visual style.

        Parameters
        ----------
        point_size_range : tuple of (min, max), optional
            Range for mapping values to circle sizes.
        line_width : float, optional
            Width of the stick lines.
        line_style : str, optional
            Line style for sticks (e.g. '--', '-.', ':').
        line_alpha : float, optional
            Transparency of stick lines.
        annotation_fontsize : float, optional
            Font size for value annotations.
        annotation_format : str, optional
            Format string for value annotations (e.g. '{:.3g}').
        annotation_gap_padding : float, optional
            Extra padding around annotation text in data coordinates.
        edgecolor : str, optional
            Edge color of lollipop circles.
        edge_linewidth : float, optional
            Edge width of lollipop circles.
        point_alpha : float, optional
            Transparency of lollipop circles.
        error_capsize : float, optional
            Length of error bar caps (in points).
        error_linewidth : float, optional
            Line width of error bars.
        error_color : str, optional
            Color of error bars. None follows each point's category color.

        Returns
        -------
        self : LollipopPlot
            For method chaining.
        """
        if point_size_range is not None:
            self._style["point_size_range"] = point_size_range
        if line_width is not None:
            self._style["line_width"] = line_width
        if line_style is not None:
            self._style["line_style"] = line_style
        if line_alpha is not None:
            self._style["line_alpha"] = line_alpha
        if annotation_fontsize is not None:
            self._style["annotation_fontsize"] = annotation_fontsize
        if annotation_format is not None:
            self._style["annotation_format"] = annotation_format
        if annotation_gap_padding is not None:
            self._style["annotation_gap_padding"] = annotation_gap_padding
        if edgecolor is not None:
            self._style["edgecolor"] = edgecolor
        if edge_linewidth is not None:
            self._style["edge_linewidth"] = edge_linewidth
        if point_alpha is not None:
            self._style["point_alpha"] = point_alpha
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
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        axis_labelsize: Optional[int] = None,
        title_size: Optional[int] = None,
        xtick_labelsize: Optional[int] = None,
        ytick_labelsize: Optional[int] = None,
        xlabel_pad: Optional[float] = None,
        ylabel_pad: Optional[float] = None,
        ytick_pad: Optional[float] = None,
        ytick_fontweight: Optional[str] = None,
        show_top_right_spines: Optional[bool] = None,
        spine_linewidth: Optional[float] = None,
        xlim: Optional[Tuple[float, float]] = None,
        n_xticks: Optional[int] = None,
    ) -> "LollipopPlot":
        """
        Configure axes appearance.

        Parameters
        ----------
        xlabel : str, optional
            X-axis label.
        ylabel : str, optional
            Y-axis label.
        title : str, optional
            Plot title.
        axis_labelsize : int, optional
            Font size of axis labels.
        title_size : int, optional
            Font size of title.
        xtick_labelsize : int, optional
            Font size of x-axis tick labels.
        ytick_labelsize : int, optional
            Font size of y-axis tick labels.
        xlabel_pad : float, optional
            Distance between xlabel and x-axis ticks (in points).
        ylabel_pad : float, optional
            Distance between ylabel and y-axis spines (in points).
        ytick_pad : float, optional
            Distance between y-axis variable labels and spines (in points).
        ytick_fontweight : str, optional
            Font weight for y-axis variable labels (e.g. 'normal', 'bold').
        show_top_right_spines : bool, optional
            Whether to show top and right spines.
        spine_linewidth : float, optional
            Width of all visible spine lines.
        xlim : tuple, optional
            X-axis limits (min, max).
        n_xticks : int, optional
            Number of ticks on the x-axis.

        Returns
        -------
        self : LollipopPlot
            For method chaining.
        """
        if xlabel is not None:
            self._axes_settings["xlabel"] = xlabel
        if ylabel is not None:
            self._axes_settings["ylabel"] = ylabel
        if title is not None:
            self._axes_settings["title"] = title
        if axis_labelsize is not None:
            self._axes_settings["axis_labelsize"] = axis_labelsize
        if title_size is not None:
            self._axes_settings["title_size"] = title_size
        if xtick_labelsize is not None:
            self._axes_settings["xtick_labelsize"] = xtick_labelsize
        if ytick_labelsize is not None:
            self._axes_settings["ytick_labelsize"] = ytick_labelsize
        if xlabel_pad is not None:
            self._axes_settings["xlabel_pad"] = xlabel_pad
        if ylabel_pad is not None:
            self._axes_settings["ylabel_pad"] = ylabel_pad
        if ytick_pad is not None:
            self._axes_settings["ytick_pad"] = ytick_pad
        if ytick_fontweight is not None:
            self._axes_settings["ytick_fontweight"] = ytick_fontweight
        if show_top_right_spines is not None:
            self._axes_settings["show_top_right_spines"] = show_top_right_spines
        if spine_linewidth is not None:
            self._axes_settings["spine_linewidth"] = spine_linewidth
        if xlim is not None:
            self._axes_settings["xlim"] = xlim
        if n_xticks is not None:
            self._axes_settings["n_xticks"] = n_xticks
        return self

    def set_groups(
        self,
        groups: List[str],
        colors: Optional[Dict[str, str]] = None,
        alpha: Optional[float] = None,
    ) -> "LollipopPlot":
        """
        Configure background group bands.

        Parameters
        ----------
        groups : list of str
            Group label for each variable (same length as variables).
            Consecutive identical values are merged into a single band.
        colors : dict, optional
            Mapping group name -> background color.
        alpha : float, optional
            Transparency of background bands.

        Returns
        -------
        self : LollipopPlot
            For method chaining.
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

    def set_size_legend(
        self,
        sizes: List[float],
        title: Optional[str] = None,
        loc: Optional[str] = None,
        bbox: Optional[Tuple[float, float]] = None,
        fontsize: Optional[int] = None,
        labelspacing: Optional[float] = None,
    ) -> "LollipopPlot":
        """
        Configure the size legend showing reference circle sizes.

        Parameters
        ----------
        sizes : list of float
            Reference values to display (e.g. [0.1, 0.35, 0.6, 0.9]).
        title : str, optional
            Legend title.
        loc : str, optional
            Legend location.
        bbox : tuple, optional
            Bounding box anchor (x, y).
        fontsize : int, optional
            Font size.
        labelspacing : float, optional
            Vertical spacing between entries.

        Returns
        -------
        self : LollipopPlot
            For method chaining.
        """
        self._size_legend_settings["show"] = True
        self._size_legend_settings["sizes"] = list(sizes)
        if title is not None:
            self._size_legend_settings["title"] = title
        if loc is not None:
            self._size_legend_settings["loc"] = loc
        if bbox is not None:
            self._size_legend_settings["bbox"] = bbox
        if fontsize is not None:
            self._size_legend_settings["fontsize"] = fontsize
        if labelspacing is not None:
            self._size_legend_settings["labelspacing"] = labelspacing
        return self

    def set_legend(
        self,
        show: Optional[bool] = None,
        loc: Optional[str] = None,
        bbox: Optional[Tuple[float, float]] = None,
        fontsize: Optional[int] = None,
        frameon: Optional[bool] = None,
        markerscale: Optional[float] = None,
    ) -> "LollipopPlot":
        """
        Configure the category legend.

        Parameters
        ----------
        show : bool, optional
            Whether to show the category legend.
        loc : str, optional
            Legend location.
        bbox : tuple, optional
            Bounding box anchor (x, y).
        fontsize : int, optional
            Font size.
        frameon : bool, optional
            Whether to show frame.
        markerscale : float, optional
            Scale factor for legend markers.

        Returns
        -------
        self : LollipopPlot
            For method chaining.
        """
        if show is not None:
            self._legend_settings["show"] = show
        if loc is not None:
            self._legend_settings["loc"] = loc
        if bbox is not None:
            self._legend_settings["bbox"] = bbox
        if fontsize is not None:
            self._legend_settings["fontsize"] = fontsize
        if frameon is not None:
            self._legend_settings["frameon"] = frameon
        if markerscale is not None:
            self._legend_settings["markerscale"] = markerscale
        return self

    def save_legend(
        self,
        filepath: str,
        figsize: Tuple[float, float] = (3, 2),
        dpi: int = 300,
        **kwargs,
    ):
        """
        Save only the category legend as a standalone file.

        Parameters
        ----------
        filepath : str
            Output file path (e.g. 'legend.svg', 'legend.png').
        figsize : tuple, default=(3, 2)
            Figure size for the legend.
        dpi : int, default=300
            Resolution.
        **kwargs
            Additional arguments passed to fig.savefig.
        """
        self._resolve_palette()

        if self.categories is None or self.palette is None:
            raise ValueError("save_legend requires categories and palette to be set")

        fig_leg, ax_leg = plt.subplots(figsize=figsize, dpi=dpi)
        ax_leg.axis("off")

        handles = []
        for cat in self.unique_categories:
            color = self.palette[cat]
            handle = Line2D(
                [0], [0],
                marker="o",
                color=color,
                linestyle="None",
                markersize=10,
                markerfacecolor=color,
                markeredgecolor=self._style["edgecolor"],
                label=cat,
            )
            handles.append(handle)

        ax_leg.legend(
            handles=handles,
            loc="center",
            fontsize=self._legend_settings["fontsize"],
            frameon=self._legend_settings["frameon"],
            markerscale=self._legend_settings["markerscale"],
        )

        fig_leg.savefig(filepath, bbox_inches="tight", **kwargs)
        plt.close(fig_leg)
        print(f"Legend saved to: {filepath}")

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, return_ax: bool = False) -> Optional[plt.Axes]:
        """
        Generate the lollipop plot.

        Parameters
        ----------
        return_ax : bool, default=False
            Whether to return the axes object.

        Returns
        -------
        ax : plt.Axes or None
            Axes object if return_ax=True.
        """
        self._create_figure()

        # Resolve palette
        self._resolve_palette()

        # Y positions: top-to-bottom means first variable at the top
        self.y_positions = np.arange(self.n_items - 1, -1, -1, dtype=float)

        # Set x limits early so text gap computation has correct data coords
        if self._axes_settings["xlim"] is not None:
            self.ax.set_xlim(self._axes_settings["xlim"])
        else:
            margin = max(self.values) * 0.15
            self.ax.set_xlim(0, max(self.values) + margin)

        self.ax.set_ylim(-0.5, self.n_items - 0.5)

        # Draw group backgrounds first (behind everything)
        self._draw_group_backgrounds()

        # Draw lollipops (sticks, annotations, heads)
        self._draw_lollipops()

        # Legends
        self._draw_category_legend()
        self._draw_size_legend()

        # Configure axes
        self._configure_axes()

        # Layout
        self._apply_tight_layout()

        if return_ax:
            return self.ax

    # ------------------------------------------------------------------
    # Private rendering helpers
    # ------------------------------------------------------------------

    def _resolve_palette(self):
        """Build color mapping from categories or default single color."""
        if self.categories is None:
            # No categories — use first default color for all
            self._color_list = [DEFAULT_COLORS[0]] * self.n_items
            return

        if self.palette is None:
            # Auto-assign default colors
            colors = DEFAULT_COLORS * (
                len(self.unique_categories) // len(DEFAULT_COLORS) + 1
            )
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

        # Merge consecutive identical groups into spans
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
                y_bottom,
                y_top,
                facecolor=color,
                alpha=alpha,
                edgecolor="none",
                zorder=0,
            )

    def _draw_lollipops(self):
        """Draw sticks, annotations, and circle heads."""
        # Need renderer to measure text extents
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()

        fmt = self._style["annotation_format"]
        fontsize = self._style["annotation_fontsize"]
        gap_padding = self._style["annotation_gap_padding"]
        size_min, size_max = self._style["point_size_range"]
        val_min, val_max = self.values.min(), self.values.max()

        for i in range(self.n_items):
            val = self.values[i]
            y = self.y_positions[i]
            color = self._color_list[i]
            text_str = fmt.format(val)

            # Text position: midpoint of the stick
            text_x = val / 2.0

            # Measure text width in data coordinates
            t = self.ax.text(
                text_x,
                y,
                text_str,
                fontsize=fontsize,
                ha="center",
                va="center",
                color=color,
                zorder=5,
            )
            bbox = t.get_window_extent(renderer)
            data_bbox = bbox.transformed(self.ax.transData.inverted())
            gap_half = (data_bbox.x1 - data_bbox.x0) / 2.0 + gap_padding

            # Draw left segment of stick
            left_end = text_x - gap_half
            if left_end > 0:
                self.ax.plot(
                    [0, left_end],
                    [y, y],
                    linestyle=self._style["line_style"],
                    linewidth=self._style["line_width"],
                    color=color,
                    alpha=self._style["line_alpha"],
                    zorder=2,
                )

            # Draw right segment of stick
            right_start = text_x + gap_half
            if right_start < val:
                self.ax.plot(
                    [right_start, val],
                    [y, y],
                    linestyle=self._style["line_style"],
                    linewidth=self._style["line_width"],
                    color=color,
                    alpha=self._style["line_alpha"],
                    zorder=2,
                )

            # Circle head — size proportional to value
            if val_max > val_min:
                size = size_min + (size_max - size_min) * (val - val_min) / (
                    val_max - val_min
                )
            else:
                size = (size_min + size_max) / 2.0

            self.ax.scatter(
                [val],
                [y],
                s=size,
                color=color,
                alpha=self._style["point_alpha"],
                edgecolor=self._style["edgecolor"],
                linewidth=self._style["edge_linewidth"],
                zorder=4,
            )

            # Error bar
            if self.errors is not None:
                err = self.errors[i]
                err_color = self._style["error_color"] or color
                err_lw = self._style["error_linewidth"]
                capsize = (
                    self._style["error_capsize"] / 100.0
                )  # convert to y-axis fraction

                # Horizontal bar
                self.ax.plot(
                    [val - err, val + err],
                    [y, y],
                    color=err_color,
                    linewidth=err_lw,
                    solid_capstyle="butt",
                    zorder=3,
                )
                # Vertical caps
                for ex in [val - err, val + err]:
                    self.ax.plot(
                        [ex, ex],
                        [y - capsize, y + capsize],
                        color=err_color,
                        linewidth=err_lw,
                        zorder=3,
                    )

    def _draw_category_legend(self):
        """Draw category color legend."""
        if self.categories is None or not self._legend_settings["show"]:
            return

        handles = []
        for cat in self.unique_categories:
            color = self.palette[cat]
            handle = Line2D(
                [0],
                [0],
                marker="o",
                color=color,
                linestyle="None",
                markersize=10,
                markerfacecolor=color,
                markeredgecolor=self._style["edgecolor"],
                label=cat,
            )
            handles.append(handle)

        legend_kwargs = {
            "handles": handles,
            "loc": self._legend_settings["loc"],
            "fontsize": self._legend_settings["fontsize"],
            "frameon": self._legend_settings["frameon"],
            "markerscale": self._legend_settings["markerscale"],
        }
        if self._legend_settings["bbox"] is not None:
            legend_kwargs["bbox_to_anchor"] = self._legend_settings["bbox"]

        self._category_legend = self.ax.legend(**legend_kwargs)
        # Keep this legend when adding size legend
        self.ax.add_artist(self._category_legend)

    def _draw_size_legend(self):
        """Draw size reference legend."""
        if not self._size_legend_settings["show"]:
            return

        ref_sizes = self._size_legend_settings["sizes"]
        size_min, size_max = self._style["point_size_range"]
        val_min, val_max = self.values.min(), self.values.max()

        handles = []
        for ref_val in ref_sizes:
            if val_max > val_min:
                s = size_min + (size_max - size_min) * (ref_val - val_min) / (
                    val_max - val_min
                )
            else:
                s = (size_min + size_max) / 2.0
            # Clamp
            s = max(size_min, min(size_max, s))

            handle = Line2D(
                [0],
                [0],
                marker="o",
                color="#888888",
                linestyle="None",
                markersize=np.sqrt(s),
                markerfacecolor="#aaccdd",
                markeredgecolor="white",
                label=str(ref_val),
            )
            handles.append(handle)

        legend_kwargs = {
            "handles": handles,
            "loc": self._size_legend_settings["loc"],
            "fontsize": self._size_legend_settings["fontsize"],
            "labelspacing": self._size_legend_settings["labelspacing"],
            "frameon": False,
        }
        if self._size_legend_settings["title"] is not None:
            legend_kwargs["title"] = self._size_legend_settings["title"]
        if self._size_legend_settings["bbox"] is not None:
            legend_kwargs["bbox_to_anchor"] = self._size_legend_settings["bbox"]

        self.ax.legend(**legend_kwargs)

    def _configure_axes(self):
        """Configure axes appearance."""
        # Y-axis: variable names with category-colored labels
        self.ax.set_yticks(self.y_positions)
        self.ax.set_yticklabels(self.variables)

        ytick_size = (
            self._axes_settings["ytick_labelsize"]
            if self._axes_settings["ytick_labelsize"] is not None
            else self._axes_settings["axis_labelsize"]
        )

        # Color each y-tick label by its category color
        for tick_label, color in zip(self.ax.get_yticklabels(), self._color_list):
            tick_label.set_color(color)
            tick_label.set_fontsize(ytick_size)
            tick_label.set_fontweight(self._axes_settings["ytick_fontweight"])

        # Remove y-axis ticks (keep labels)
        self.ax.tick_params(axis="y", length=0, pad=self._axes_settings["ytick_pad"])

        xtick_size = (
            self._axes_settings["xtick_labelsize"]
            if self._axes_settings["xtick_labelsize"] is not None
            else self._axes_settings["axis_labelsize"]
        )
        self.ax.tick_params(axis="x", labelsize=xtick_size)

        # Number of x-axis ticks
        if self._axes_settings["n_xticks"] is not None:
            import matplotlib.ticker as ticker

            self.ax.xaxis.set_major_locator(
                ticker.MaxNLocator(nbins=self._axes_settings["n_xticks"])
            )

        # X-axis label
        xlabel_kwargs = {"fontsize": self._axes_settings["axis_labelsize"]}
        if self._axes_settings["xlabel_pad"] is not None:
            xlabel_kwargs["labelpad"] = self._axes_settings["xlabel_pad"]
        self.ax.set_xlabel(self._axes_settings["xlabel"], **xlabel_kwargs)

        # Y-axis label — the colored variable names serve as ylabel
        ylabel_kwargs = {"fontsize": self._axes_settings["axis_labelsize"]}
        if self._axes_settings["ylabel_pad"] is not None:
            ylabel_kwargs["labelpad"] = self._axes_settings["ylabel_pad"]
        self.ax.set_ylabel(self._axes_settings["ylabel"], **ylabel_kwargs)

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

        # Spine linewidth
        if self._axes_settings["spine_linewidth"] is not None:
            for spine in self.ax.spines.values():
                if spine.get_visible():
                    spine.set_linewidth(self._axes_settings["spine_linewidth"])
