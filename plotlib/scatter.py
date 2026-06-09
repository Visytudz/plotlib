import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional, Union, List, Dict, Tuple

from .base import BasePlot


class ScatterPlot(BasePlot):
    """
    High-quality 2D scatter plot for publication-level figures.
    Supports categorical labels or continuous values (heatmap mode).

    Examples
    --------
    Basic usage with labels:
    >>> coords = np.random.randn(1000, 2)
    >>> labels = np.random.choice(['A', 'B', 'C'], 1000)
    >>> plot = ScatterPlot(coords).with_labels(labels)
    >>> plot.set_style(point_size=30, alpha=0.7)
    >>> plot.set_axes(xlabel='PC1', ylabel='PC2', title='PCA')
    >>> plot.show()

    Heatmap mode with continuous values:
    >>> values = np.random.rand(1000)
    >>> plot = ScatterPlot(coords).with_values(values, cmap='viridis')
    >>> plot.set_colorbar(label='Expression Level')
    >>> plot.show()

    With arrows:
    >>> arrows = [{'start': (0, 0), 'end': (1, 1), 'color': 'red', 'width': 3}]
    >>> plot = ScatterPlot(coords).with_labels(labels).add_arrows(arrows)
    >>> plot.show()

    Advanced usage:
    >>> plot = (ScatterPlot(coords, figsize=(12, 10))
    ...         .with_values(values, cmap='coolwarm', vmin=0, vmax=1)
    ...         .set_style(point_size=50, alpha=0.8, edgecolor='black', linewidth=0.5)
    ...         .set_axes(xlabel='UMAP 1', ylabel='UMAP 2', show_grid=True)
    ...         .set_colorbar(label='Score', orientation='horizontal')
    ...         .add_arrows(arrows))
    >>> ax = plot.plot(return_ax=True)
    """

    def __init__(
        self,
        coords: Union[np.ndarray, pd.DataFrame],
        figsize: Tuple[float, float] = (8, 6),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
    ):
        """
        Initialize ScatterPlot with coordinates.

        Parameters
        ----------
        coords : np.ndarray or pd.DataFrame
            2D coordinates, shape (n_samples, 2)
        figsize : tuple, default=(8, 6)
            Figure size (width, height)
        dpi : int, default=300
            Resolution
        ax : plt.Axes, optional
            Existing axes to plot on
        """
        # Initialize base class
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)

        # Process coordinates
        if isinstance(coords, pd.DataFrame):
            self.coords = coords.values
        else:
            self.coords = np.asarray(coords)

        if self.coords.shape[1] != 2:
            raise ValueError(f"coords must have shape (n, 2), got {self.coords.shape}")

        self.x = self.coords[:, 0]
        self.y = self.coords[:, 1]
        self.n_points = len(self.x)

        # Data mode: 'labels' or 'values'
        self.mode = None
        self.labels = None
        self.values = None
        self.unique_labels = None

        # Style settings
        self._style = {
            "point_size": 10,
            "alpha": 0.6,
            "edgecolor": "none",
            "linewidth": 0,
        }

        # Label mode settings
        self._label_settings = {
            "palette": None,
            "show_legend": True,
            "legend_loc": "center left",
            "legend_bbox": (1.02, 0.5),
            "legend_ncol": 1,
            "legend_markerscale": 1.5,
            "legend_frameon": False,
            "legend_handletextpad": None,  # Space between marker and text
            "legend_labelspacing": None,  # Vertical space between entries
            "show_labels": False,
            "label_size": 12,
            "label_weight": "bold",
            "label_color": "black",
            "label_bbox": None,
        }

        # Value mode settings
        self._value_settings = {
            "cmap": "viridis",
            "vmin": None,
            "vmax": None,
            "show_colorbar": True,
            "colorbar_label": None,
            "colorbar_orientation": "vertical",
            "colorbar_shrink": 0.8,
            "colorbar_aspect": 20,  # Length-to-width ratio (default: 20)
            "colorbar_pad": None,  # Distance from plot (default: 0.05 for vertical, 0.15 for horizontal)
            "colorbar_n_ticks": None,  # Number of ticks on colorbar
        }

        # Axes settings
        self._axes_settings = {
            "xlabel": "Dimension 1",
            "ylabel": "Dimension 2",
            "title": None,
            "axis_labelsize": 14,
            "title_size": 16,
            "show_grid": False,
            "spine_linewidth": 1.0,
            "tick_width": 1.0,
            "tick_labelsize": None,
            "show_top_right_spines": False,
            "show_ticks": True,
            "n_ticks": None,
            "equal_aspect": True,
            "data_margin": 0.02,
            "data_padding": None,
            "fit_data_limits": True,
            "fit_bounds": "auto",
            "fill_canvas": False,
        }

        # KDE settings
        self._kde_settings = {
            "show_kde": False,
            "kde_alpha": 0.2,
            "kde_fill": True,
            "kde_levels": 10,
        }

        # Arrows
        self.arrows = []
        self._arrow_defaults = {
            "color": "black",
            "width": 2.0,
            "alpha": 0.8,
            "head_width": 0.15,
            "head_length": 0.15,
        }

        # Highlight points
        self._highlights = []

        # Scaling
        self.scale = None

    def with_labels(
        self,
        labels: Union[np.ndarray, pd.Series, List],
        palette: Optional[Union[str, List, Dict]] = None,
    ) -> "ScatterPlot":
        """
        Set categorical labels for coloring points.

        Parameters
        ----------
        labels : array-like
            Category labels for each point
        palette : str, list, or dict, optional
            Color scheme. Can be seaborn palette name, list of colors, or dict {label: color}

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if self.mode == "values":
            raise ValueError("Cannot use both labels and values mode. Choose one.")

        self.mode = "labels"

        if isinstance(labels, pd.Series):
            self.labels = labels.values
        else:
            self.labels = np.asarray(labels)

        if len(self.labels) != self.n_points:
            raise ValueError(
                f"labels length {len(self.labels)} != coords length {self.n_points}"
            )

        self.unique_labels = np.unique(self.labels)

        if palette is not None:
            self._label_settings["palette"] = palette

        return self

    def with_values(
        self,
        values: Union[np.ndarray, pd.Series, List],
        cmap: str = "viridis",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> "ScatterPlot":
        """
        Set continuous values for heatmap coloring.

        Parameters
        ----------
        values : array-like
            Continuous values for each point
        cmap : str, default='viridis'
            Colormap name (e.g., 'viridis', 'plasma', 'coolwarm', 'RdYlBu_r')
        vmin : float, optional
            Minimum value for color scaling
        vmax : float, optional
            Maximum value for color scaling

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if self.mode == "labels":
            raise ValueError("Cannot use both labels and values mode. Choose one.")

        self.mode = "values"

        if isinstance(values, pd.Series):
            self.values = values.values
        else:
            self.values = np.asarray(values)

        if len(self.values) != self.n_points:
            raise ValueError(
                f"values length {len(self.values)} != coords length {self.n_points}"
            )

        self._value_settings["cmap"] = cmap
        self._value_settings["vmin"] = vmin
        self._value_settings["vmax"] = vmax

        return self

    def set_style(
        self,
        point_size: Optional[float] = None,
        alpha: Optional[float] = None,
        edgecolor: Optional[str] = None,
        linewidth: Optional[float] = None,
    ) -> "ScatterPlot":
        """
        Configure point style.

        Parameters
        ----------
        point_size : float, optional
            Size of scatter points
        alpha : float, optional
            Transparency (0-1)
        edgecolor : str, optional
            Edge color of points
        linewidth : float, optional
            Edge width of points

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if point_size is not None:
            self._style["point_size"] = point_size
        if alpha is not None:
            self._style["alpha"] = alpha
        if edgecolor is not None:
            self._style["edgecolor"] = edgecolor
        if linewidth is not None:
            self._style["linewidth"] = linewidth
        return self

    def set_legend(
        self,
        show_legend: Optional[bool] = None,
        loc: Optional[str] = None,
        bbox: Optional[Tuple[float, float]] = None,
        ncol: Optional[int] = None,
        markerscale: Optional[float] = None,
        frameon: Optional[bool] = None,
        handletextpad: Optional[float] = None,
        labelspacing: Optional[float] = None,
    ) -> "ScatterPlot":
        """
        Configure legend (only for label mode).

        Parameters
        ----------
        show_legend : bool, optional
            Whether to show legend
        loc : str, optional
            Legend location
        bbox : tuple, optional
            Legend bounding box position (x, y)
        ncol : int, optional
            Number of legend columns
        markerscale : float, optional
            Scale factor for legend markers
        frameon : bool, optional
            Whether to show legend frame
        handletextpad : float, optional
            Horizontal space between marker and text (default: 0.8)
        labelspacing : float, optional
            Vertical space between legend entries (default: 0.5)

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if show_legend is not None:
            self._label_settings["show_legend"] = show_legend
        if loc is not None:
            self._label_settings["legend_loc"] = loc
        if bbox is not None:
            self._label_settings["legend_bbox"] = bbox
        if ncol is not None:
            self._label_settings["legend_ncol"] = ncol
        if markerscale is not None:
            self._label_settings["legend_markerscale"] = markerscale
        if frameon is not None:
            self._label_settings["legend_frameon"] = frameon
        if handletextpad is not None:
            self._label_settings["legend_handletextpad"] = handletextpad
        if labelspacing is not None:
            self._label_settings["legend_labelspacing"] = labelspacing
        return self

    def set_labels_display(
        self,
        show_labels: Optional[bool] = None,
        label_size: Optional[int] = None,
        label_weight: Optional[str] = None,
        label_color: Optional[str] = None,
        label_bbox: Optional[Dict] = None,
    ) -> "ScatterPlot":
        """
        Configure cluster labels at centers (only for label mode).

        Parameters
        ----------
        show_labels : bool, optional
            Whether to show labels at cluster centers
        label_size : int, optional
            Font size of labels
        label_weight : str, optional
            Font weight ('normal', 'bold', etc.)
        label_color : str, optional
            Color of labels
        label_bbox : dict, optional
            Label background box style

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if show_labels is not None:
            self._label_settings["show_labels"] = show_labels
        if label_size is not None:
            self._label_settings["label_size"] = label_size
        if label_weight is not None:
            self._label_settings["label_weight"] = label_weight
        if label_color is not None:
            self._label_settings["label_color"] = label_color
        if label_bbox is not None:
            self._label_settings["label_bbox"] = label_bbox
        return self

    def set_colorbar(
        self,
        show_colorbar: Optional[bool] = None,
        label: Optional[str] = None,
        orientation: Optional[str] = None,
        shrink: Optional[float] = None,
        aspect: Optional[float] = None,
        pad: Optional[float] = None,
        n_ticks: Optional[int] = None,
    ) -> "ScatterPlot":
        """
        Configure colorbar (only for value mode).

        Parameters
        ----------
        show_colorbar : bool, optional
            Whether to show colorbar
        label : str, optional
            Colorbar label
        orientation : str, optional
            'vertical' or 'horizontal'
        shrink : float, optional
            Colorbar size shrink factor (0-1)
        aspect : float, optional
            Length-to-width ratio of colorbar (default: 20). Lower values make it shorter/wider.
        pad : float, optional
            Distance between colorbar and plot (default: 0.05 for vertical, 0.15 for horizontal)
        n_ticks : int, optional
            Number of ticks on the colorbar

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if show_colorbar is not None:
            self._value_settings["show_colorbar"] = show_colorbar
        if label is not None:
            self._value_settings["colorbar_label"] = label
        if orientation is not None:
            self._value_settings["colorbar_orientation"] = orientation
        if shrink is not None:
            self._value_settings["colorbar_shrink"] = shrink
        if aspect is not None:
            self._value_settings["colorbar_aspect"] = aspect
        if pad is not None:
            self._value_settings["colorbar_pad"] = pad
        if n_ticks is not None:
            self._value_settings["colorbar_n_ticks"] = n_ticks
        return self

    def set_axes(
        self,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        axis_labelsize: Optional[int] = None,
        title_size: Optional[int] = None,
        show_grid: Optional[bool] = None,
        spine_linewidth: Optional[float] = None,
        show_top_right_spines: Optional[bool] = None,
        show_ticks: Optional[bool] = None,
        tick_labelsize: Optional[int] = None,
        n_ticks: Optional[int] = None,
        equal_aspect: Optional[bool] = None,
        data_margin: Optional[float] = None,
        data_padding: Optional[Union[float, Tuple[float, float]]] = None,
        fit_data_limits: Optional[bool] = None,
        fit_bounds: Optional[str] = None,
        fill_canvas: Optional[bool] = None,
    ) -> "ScatterPlot":
        """
        Configure axes appearance.

        Parameters
        ----------
        xlabel : str, optional
            X-axis label
        ylabel : str, optional
            Y-axis label
        title : str, optional
            Plot title
        axis_labelsize : int, optional
            Font size of axis labels
        title_size : int, optional
            Font size of title
        show_grid : bool, optional
            Whether to show grid
        spine_linewidth : float, optional
            Width of axis spines
        show_top_right_spines : bool, optional
            Whether to show top and right spines
        show_ticks : bool, optional
            Whether to show tick marks
        tick_labelsize : int, optional
            Font size of tick labels
        n_ticks : int, optional
            Number of ticks on each axis
        equal_aspect : bool, optional
            Whether one x data unit and one y data unit should have the same
            visual length. Enabled by default for coordinate embeddings and
            spatial coordinates.
        data_margin : float, optional
            Fractional margin around the data. Defaults to 0.02.
        data_padding : float or tuple, optional
            Absolute padding in data units. If provided, this takes precedence
            over ``data_margin``. A tuple is interpreted as ``(x_pad, y_pad)``.
        fit_data_limits : bool, optional
            Set x/y limits from the point data so the cloud is maximized while
            preserving equal x/y scale and the requested figure size.
        fit_bounds : {"auto", "data", "artists"}, optional
            Bounds used for automatic x/y limits. ``"data"`` uses only point
            coordinates and highlights. ``"artists"`` uses Matplotlib's
            plotted artist bounds, including KDE contours. ``"auto"`` uses
            artist bounds when KDE is enabled and data bounds otherwise.
        fill_canvas : bool, optional
            Let the axes fill the whole figure canvas. Useful for panel images
            without ticks or axis labels.

        Returns
        -------
        self : ScatterPlot
            For method chaining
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
        if show_grid is not None:
            self._axes_settings["show_grid"] = show_grid
        if spine_linewidth is not None:
            self._axes_settings["spine_linewidth"] = spine_linewidth
        if show_top_right_spines is not None:
            self._axes_settings["show_top_right_spines"] = show_top_right_spines
        if show_ticks is not None:
            self._axes_settings["show_ticks"] = show_ticks
        if tick_labelsize is not None:
            self._axes_settings["tick_labelsize"] = tick_labelsize
        if n_ticks is not None:
            self._axes_settings["n_ticks"] = n_ticks
        if equal_aspect is not None:
            self._axes_settings["equal_aspect"] = equal_aspect
        if data_margin is not None:
            self._axes_settings["data_margin"] = data_margin
        if data_padding is not None:
            self._axes_settings["data_padding"] = data_padding
        if fit_data_limits is not None:
            self._axes_settings["fit_data_limits"] = fit_data_limits
        if fit_bounds is not None:
            if fit_bounds not in {"auto", "data", "artists"}:
                raise ValueError('fit_bounds must be "auto", "data", or "artists"')
            self._axes_settings["fit_bounds"] = fit_bounds
        if fill_canvas is not None:
            self._axes_settings["fill_canvas"] = fill_canvas
        return self

    def set_kde(
        self,
        show_kde: Optional[bool] = None,
        kde_alpha: Optional[float] = None,
        kde_fill: Optional[bool] = None,
        kde_levels: Optional[int] = None,
    ) -> "ScatterPlot":
        """
        Configure KDE contour overlay (only for label mode).

        Parameters
        ----------
        show_kde : bool, optional
            Whether to show KDE contours
        kde_alpha : float, optional
            KDE transparency
        kde_fill : bool, optional
            Whether to fill KDE contours
        kde_levels : int, optional
            Number of KDE contour levels

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        if show_kde is not None:
            self._kde_settings["show_kde"] = show_kde
        if kde_alpha is not None:
            self._kde_settings["kde_alpha"] = kde_alpha
        if kde_fill is not None:
            self._kde_settings["kde_fill"] = kde_fill
        if kde_levels is not None:
            self._kde_settings["kde_levels"] = kde_levels
        return self

    def add_arrows(
        self,
        arrows: List[Dict],
        default_color: Optional[str] = None,
        default_width: Optional[float] = None,
        default_alpha: Optional[float] = None,
    ) -> "ScatterPlot":
        """
        Add arrows to the plot.

        Parameters
        ----------
        arrows : list of dict
            List of arrow specifications. Each dict can contain:
            - 'start': tuple (x, y) - required
            - 'end': tuple (x, y) - required
            - 'color': str - optional
            - 'width': float - optional
            - 'alpha': float - optional
        default_color : str, optional
            Default color for arrows
        default_width : float, optional
            Default width for arrows
        default_alpha : float, optional
            Default alpha for arrows

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        self.arrows.extend(arrows)

        if default_color is not None:
            self._arrow_defaults["color"] = default_color
        if default_width is not None:
            self._arrow_defaults["width"] = default_width
        if default_alpha is not None:
            self._arrow_defaults["alpha"] = default_alpha

        return self

    def add_highlights(
        self,
        coords: Union[np.ndarray, List],
        marker: str = "*",
        size: float = 300,
        facecolor: str = "white",
        edgecolor: str = "black",
        linewidth: float = 1.5,
        alpha: float = 1.0,
        zorder: int = 1000,
        label: Optional[str] = None,
    ) -> "ScatterPlot":
        """
        Overlay additional highlight points on the scatter plot.

        Can be called either before or after ``plot()`` / ``show()``.
        When called after the figure is already rendered the points are
        drawn immediately onto the existing axes.

        Parameters
        ----------
        coords : array-like, shape (n, 2) or (2,)
            Coordinates of the highlight points.
        marker : str, default='*'
            Matplotlib marker style (e.g. '*', 'o', 'D', 's', '^').
        size : float, default=300
            Marker size (same units as ``set_style(point_size=...)``)).
        facecolor : str, default='white'
            Fill color of the markers.
        edgecolor : str, default='black'
            Edge color of the markers.
        linewidth : float, default=1.5
            Edge line width.
        alpha : float, default=1.0
            Transparency (0-1).
        zorder : int, default=1000
            Drawing order (higher = on top).
        label : str, optional
            Label for the legend entry. If None, the points are not
            added to the legend.

        Returns
        -------
        self : ScatterPlot
            For method chaining.

        Examples
        --------
        >>> plot = ScatterPlot(coords).with_labels(labels)
        >>> plot.show()
        >>> # Add star highlights after rendering
        >>> plot.add_highlights([(-1.5, 2.0), (3.0, -0.5)], marker='*', size=400,
        ...                     facecolor='gold', edgecolor='black', linewidth=1.5)
        """
        pts = np.asarray(coords, dtype=float)
        if pts.ndim == 1:
            pts = pts[np.newaxis, :]  # single point → (1, 2)
        if pts.shape[1] != 2:
            raise ValueError(
                f"highlight coords must have shape (n, 2) or (2,), got {pts.shape}"
            )

        spec = dict(
            coords=pts,
            marker=marker,
            size=size,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
            label=label,
        )
        self._highlights.append(spec)

        # If already rendered, draw immediately onto the existing axes and
        # refresh the legend so the new label is included.
        if self.ax is not None:
            self._draw_single_highlight(self.ax, spec)
            self._draw_legend()

        return self

    def set_scale(self, scale: float) -> "ScatterPlot":
        """
        Apply global scaling to all size-related parameters.

        Parameters
        ----------
        scale : float
            Scaling factor

        Returns
        -------
        self : ScatterPlot
            For method chaining
        """
        self.scale = scale
        return self

    def plot(self, return_ax: bool = False) -> Optional[plt.Axes]:
        """
        Generate the plot.

        Parameters
        ----------
        return_ax : bool, default=False
            Whether to return the axes object

        Returns
        -------
        ax : plt.Axes or None
            Axes object if return_ax=True
        """
        # Apply scaling if set
        if self.scale is not None:
            self._apply_scaling()

        # Create figure if needed
        self._create_figure()

        if self._axes_settings["fill_canvas"]:
            self.tight_layout = False
            self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
            self.ax.set_position([0, 0, 1, 1])

        # Plot based on mode
        if self.mode == "labels":
            self._plot_labels()
        elif self.mode == "values":
            self._plot_values()
        else:
            # No mode set, just plot all points in one color
            self.ax.scatter(
                self.x,
                self.y,
                s=self._style["point_size"],
                alpha=self._style["alpha"],
                edgecolor=self._style["edgecolor"],
                linewidth=self._style["linewidth"],
            )

        # Draw arrows
        self._draw_arrows()

        # Draw highlight points
        self._draw_highlights()

        # Draw legend after highlights so their labels are included
        self._draw_legend()

        # Configure axes
        self._configure_axes()

        # Layout
        if not self._axes_settings["fill_canvas"]:
            self._apply_tight_layout()
        self._finalize_equal_aspect_geometry()

        if return_ax:
            return self.ax

    def _apply_scaling(self):
        """
        Apply global scaling factor to size parameters.

        Note: highlight points added via add_highlights() are intentionally
        *not* scaled — their size, linewidth and zorder are treated as
        absolute values set by the caller.
        """
        scale = self.scale
        self.figsize = (self.figsize[0] * scale, self.figsize[1] * scale)
        self._style["point_size"] = self._style["point_size"] * scale**2
        self._axes_settings["axis_labelsize"] = int(
            self._axes_settings["axis_labelsize"] * scale
        )
        self._axes_settings["title_size"] = int(
            self._axes_settings["title_size"] * scale
        )
        self._axes_settings["spine_linewidth"] = (
            self._axes_settings["spine_linewidth"] * scale
        )
        self._axes_settings["tick_width"] = self._axes_settings["tick_width"] * scale
        self._label_settings["label_size"] = int(
            self._label_settings["label_size"] * scale
        )
        self._label_settings["legend_markerscale"] = (
            self._label_settings["legend_markerscale"] * scale
        )

        if self._axes_settings["tick_labelsize"] is not None:
            self._axes_settings["tick_labelsize"] = int(
                self._axes_settings["tick_labelsize"] * scale
            )

    def _data_bounds(self) -> Tuple[float, float, float, float]:
        x_values = [self.x]
        y_values = [self.y]
        for spec in self._highlights:
            pts = spec["coords"]
            x_values.append(pts[:, 0])
            y_values.append(pts[:, 1])

        x = np.concatenate(x_values)
        y = np.concatenate(y_values)
        return (
            float(np.nanmin(x)),
            float(np.nanmax(x)),
            float(np.nanmin(y)),
            float(np.nanmax(y)),
        )

    def _artist_bounds(self) -> Tuple[float, float, float, float]:
        x_min, y_min, x_max, y_max = self.ax.dataLim.extents
        if not np.all(np.isfinite([x_min, x_max, y_min, y_max])):
            return self._data_bounds()
        if x_max <= x_min or y_max <= y_min:
            return self._data_bounds()
        return float(x_min), float(x_max), float(y_min), float(y_max)

    def _fit_bounds(self) -> Tuple[float, float, float, float]:
        source = self._axes_settings["fit_bounds"]
        if source == "auto":
            source = "artists" if self._kde_settings["show_kde"] else "data"
        if source == "artists":
            return self._artist_bounds()
        return self._data_bounds()

    def _axes_box_ratio(self) -> float:
        bbox = self.ax.get_position()
        fig_width, fig_height = self.fig.get_size_inches()
        return (bbox.width * fig_width) / (bbox.height * fig_height)

    def _fit_limits_to_axes_box(self):
        x_min, x_max, y_min, y_max = self._fit_bounds()
        x_range = x_max - x_min
        y_range = y_max - y_min
        if x_range <= 0 or y_range <= 0:
            return

        padding = self._axes_settings["data_padding"]
        if padding is not None:
            if isinstance(padding, tuple):
                x_pad, y_pad = padding
            else:
                x_pad = y_pad = padding
            x_range += 2 * x_pad
            y_range += 2 * y_pad
        else:
            margin = self._axes_settings["data_margin"]
            if margin is None:
                margin = 0
            x_range *= 1 + 2 * margin
            y_range *= 1 + 2 * margin

        target_ratio = self._axes_box_ratio()
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2

        if x_range / y_range >= target_ratio:
            x_span = x_range
            y_span = x_span / target_ratio
        else:
            y_span = y_range
            x_span = y_span * target_ratio

        self.ax.set_xlim(x_center - x_span / 2, x_center + x_span / 2)
        self.ax.set_ylim(y_center - y_span / 2, y_center + y_span / 2)

    def _finalize_equal_aspect_geometry(self):
        if not self._axes_settings["equal_aspect"]:
            return

        if self._axes_settings["fit_data_limits"]:
            self._fit_limits_to_axes_box()

        self.ax.set_aspect(
            "equal",
            adjustable="box",
        )

    def _plot_labels(self):
        """Plot in label mode (categorical)."""
        # Setup color palette
        palette = self._label_settings["palette"]
        n_labels = len(self.unique_labels)

        if palette is None:
            if n_labels <= 20:
                palette = "tab20"
            else:
                palette = sns.color_palette("husl", n_labels)

        if isinstance(palette, str):
            colors = sns.color_palette(palette, n_labels)
            color_map = {label: colors[i] for i, label in enumerate(self.unique_labels)}
        elif isinstance(palette, dict):
            color_map = palette
        else:
            color_map = {
                label: palette[i] for i, label in enumerate(self.unique_labels)
            }

        # Plot each category
        for label in self.unique_labels:
            mask = self.labels == label

            # KDE if requested
            if self._kde_settings["show_kde"]:
                try:
                    sns.kdeplot(
                        x=self.x[mask],
                        y=self.y[mask],
                        color=color_map[label],
                        fill=self._kde_settings["kde_fill"],
                        levels=self._kde_settings["kde_levels"],
                        alpha=self._kde_settings["kde_alpha"],
                        ax=self.ax,
                        warn_singular=False,
                    )
                except Exception:
                    pass

            # Scatter
            self.ax.scatter(
                self.x[mask],
                self.y[mask],
                s=self._style["point_size"],
                alpha=self._style["alpha"],
                c=[color_map[label]],
                label=str(label),
                edgecolor=self._style["edgecolor"],
                linewidth=self._style["linewidth"],
            )

        # Add cluster center labels if requested
        if self._label_settings["show_labels"]:
            for label in self.unique_labels:
                mask = self.labels == label
                center_x = np.median(self.x[mask])
                center_y = np.median(self.y[mask])

                self.ax.text(
                    center_x,
                    center_y,
                    str(label),
                    fontsize=self._label_settings["label_size"],
                    fontweight=self._label_settings["label_weight"],
                    color=self._label_settings["label_color"],
                    ha="center",
                    va="center",
                    bbox=self._label_settings["label_bbox"],
                    zorder=1000,
                )

    def _plot_values(self):
        """Plot in value mode (heatmap with continuous colormap)."""
        vmin = self._value_settings["vmin"]
        vmax = self._value_settings["vmax"]

        if vmin is None:
            vmin = np.min(self.values)
        if vmax is None:
            vmax = np.max(self.values)

        # Create scatter with colormap
        scatter = self.ax.scatter(
            self.x,
            self.y,
            c=self.values,
            s=self._style["point_size"],
            alpha=self._style["alpha"],
            cmap=self._value_settings["cmap"],
            vmin=vmin,
            vmax=vmax,
            edgecolor=self._style["edgecolor"],
            linewidth=self._style["linewidth"],
        )

        # Add colorbar
        if self._value_settings["show_colorbar"]:
            colorbar_kwargs = {
                "orientation": self._value_settings["colorbar_orientation"],
                "shrink": self._value_settings["colorbar_shrink"],
                "aspect": self._value_settings["colorbar_aspect"],
            }
            if self._value_settings["colorbar_pad"] is not None:
                colorbar_kwargs["pad"] = self._value_settings["colorbar_pad"]

            cbar = self.fig.colorbar(scatter, ax=self.ax, **colorbar_kwargs)

            if self._value_settings["colorbar_label"]:
                cbar.set_label(
                    self._value_settings["colorbar_label"],
                    fontsize=self._axes_settings["axis_labelsize"],
                )

            if self._value_settings["colorbar_n_ticks"] is not None:
                import matplotlib.ticker as ticker

                cbar.locator = ticker.MaxNLocator(
                    nbins=self._value_settings["colorbar_n_ticks"]
                )
                cbar.update_ticks()

    def _draw_legend(self):
        """
        Render the legend for label mode.

        Called after both _plot_labels() and _draw_highlights() so that
        highlight artists with labels are included in the legend.
        When show_legend is False the legend is explicitly removed so
        that any stale legend from a previous render is cleared.
        """
        if self.mode != "labels":
            return
        if self._label_settings["show_legend"]:
            legend_kwargs = {
                "loc": self._label_settings["legend_loc"],
                "bbox_to_anchor": self._label_settings["legend_bbox"],
                "ncol": self._label_settings["legend_ncol"],
                "markerscale": self._label_settings["legend_markerscale"],
                "frameon": self._label_settings["legend_frameon"],
                "fontsize": self._axes_settings["axis_labelsize"] - 2,
            }
            if self._label_settings["legend_handletextpad"] is not None:
                legend_kwargs["handletextpad"] = self._label_settings[
                    "legend_handletextpad"
                ]
            if self._label_settings["legend_labelspacing"] is not None:
                legend_kwargs["labelspacing"] = self._label_settings[
                    "legend_labelspacing"
                ]
            self.ax.legend(**legend_kwargs)
        else:
            # Remove any existing legend (e.g. from a previous render).
            legend = self.ax.get_legend()
            if legend is not None:
                legend.remove()

    def _draw_highlights(self):
        """Draw all stored highlight point groups onto self.ax."""
        for spec in self._highlights:
            self._draw_single_highlight(self.ax, spec)

    @staticmethod
    def _draw_single_highlight(ax: plt.Axes, spec: Dict):
        """Render a single highlight spec onto *ax*."""
        pts = spec["coords"]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            marker=spec["marker"],
            s=spec["size"],
            facecolors=spec["facecolor"],
            edgecolors=spec["edgecolor"],
            linewidths=spec["linewidth"],
            alpha=spec["alpha"],
            zorder=spec["zorder"],
            label=spec["label"],
        )

    def _draw_arrows(self):
        """Draw arrows on the plot."""
        for arrow_spec in self.arrows:
            if "start" not in arrow_spec or "end" not in arrow_spec:
                continue

            start = arrow_spec["start"]
            end = arrow_spec["end"]
            color = arrow_spec.get("color", self._arrow_defaults["color"])
            width = arrow_spec.get("width", self._arrow_defaults["width"])
            alpha = arrow_spec.get("alpha", self._arrow_defaults["alpha"])

            self.ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=width,
                    alpha=alpha,
                    mutation_scale=20,
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=999,
            )

    def _configure_axes(self):
        """Configure axes appearance."""
        # Labels and title
        self.ax.set_xlabel(
            self._axes_settings["xlabel"],
            fontsize=self._axes_settings["axis_labelsize"],
        )
        self.ax.set_ylabel(
            self._axes_settings["ylabel"],
            fontsize=self._axes_settings["axis_labelsize"],
        )

        if self._axes_settings["title"]:
            self.ax.set_title(
                self._axes_settings["title"],
                fontsize=self._axes_settings["title_size"],
                pad=20,
            )

        # Ticks
        if self._axes_settings["show_ticks"]:
            tick_size = (
                self._axes_settings["tick_labelsize"]
                if self._axes_settings["tick_labelsize"] is not None
                else self._axes_settings["axis_labelsize"] - 2
            )
            self.ax.tick_params(
                labelsize=tick_size, width=self._axes_settings["tick_width"]
            )
            if self._axes_settings["n_ticks"] is not None:
                self.ax.locator_params(
                    axis="both", nbins=self._axes_settings["n_ticks"]
                )
        else:
            self.ax.set_xticks([])
            self.ax.set_yticks([])

        # Spines
        for spine in self.ax.spines.values():
            spine.set_linewidth(self._axes_settings["spine_linewidth"])

        if not self._axes_settings["show_top_right_spines"]:
            self.ax.spines["top"].set_visible(False)
            self.ax.spines["right"].set_visible(False)

        # Grid
        if self._axes_settings["show_grid"]:
            self.ax.grid(True, alpha=0.3, linestyle="--")
        else:
            self.ax.grid(False)

    def save(
        self,
        filepath: str,
        dpi: Optional[int] = None,
        bbox_inches: Optional[str] = None,
        transparent: bool = False,
        **kwargs,
    ):
        """
        Save the scatter plot.

        The default ``bbox_inches=None`` preserves the requested canvas size
        from ``figsize`` and ``dpi``. Pass ``bbox_inches="tight"`` explicitly
        when the output should be cropped to visible artists such as an
        outside legend.
        """
        super().save(
            filepath,
            dpi=dpi,
            bbox_inches=bbox_inches,
            transparent=transparent,
            **kwargs,
        )

    def save_legend(
        self,
        filepath: str,
        figsize: Optional[Tuple[float, float]] = None,
        loc: Optional[str] = None,
        ncol: Optional[int] = None,
        frameon: Optional[bool] = None,
        markerscale: Optional[float] = None,
        handletextpad: Optional[float] = None,
        labelspacing: Optional[float] = None,
        dpi: Optional[int] = None,
        bbox_inches: str = "tight",
        transparent: bool = True,
        **kwargs,
    ):
        """
        Save only the legend as a standalone image.

        Includes entries for all categorical labels as well as any highlight
        groups added via add_highlights() that have a ``label`` set.
        Uses legend settings from set_legend() and directly reads from _label_settings.

        Parameters
        ----------
        filepath : str
            Output file path (supports .png, .pdf, .svg, .jpg, etc.)
        figsize : tuple, optional
            Figure size for the legend. If None, uses (3, 2)
        loc : str, optional
            Legend location. If None, uses 'center'
        ncol : int, optional
            Number of columns. If None, uses _label_settings['legend_ncol']
        frameon : bool, optional
            Whether to show frame. If None, uses _label_settings['legend_frameon']
        markerscale : float, optional
            Marker scale. If None, uses _label_settings['legend_markerscale']
        handletextpad : float, optional
            Horizontal space between marker and text. If None, uses _label_settings['legend_handletextpad']
        labelspacing : float, optional
            Vertical space between legend entries. If None, uses _label_settings['legend_labelspacing']
        dpi : int, optional
            Resolution. If None, uses the plot's dpi
        bbox_inches : str, default='tight'
            Bounding box settings
        transparent : bool, default=True
            Whether to use transparent background
        **kwargs
            Additional arguments passed to plt.savefig

        Examples
        --------
        >>> plot = ScatterPlot(coords).with_labels(labels)
        >>> plot.set_legend(ncol=2, frameon=True, handletextpad=0.5)
        >>> plot.save_legend('legend.svg')  # Uses ncol=2, frameon=True, handletextpad=0.5
        """
        # Check if we're in label mode
        if self.mode != "labels":
            raise ValueError(
                "save_legend() only works with label mode. Call with_labels() first."
            )

        # Get palette
        palette = self._label_settings["palette"]
        if palette is None:
            raise ValueError("No palette set. This shouldn't happen with label mode.")

        # Create legend handles for categorical labels
        handles = []
        labels = []
        for label in self.unique_labels:
            color = palette[label]
            handle = plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                linestyle="None",  # No line, only marker
                markerfacecolor=color,
                markersize=10,
                markeredgecolor=(
                    self._style["edgecolor"]
                    if self._style["edgecolor"] != "none"
                    else "none"
                ),
                markeredgewidth=self._style["linewidth"],
            )
            handles.append(handle)
            labels.append(str(label))

        # Append handles for highlight groups that have a label
        for spec in self._highlights:
            if spec["label"] is None:
                continue
            h = plt.Line2D(
                [0],
                [0],
                marker=spec["marker"],
                color="w",
                linestyle="None",
                markerfacecolor=spec["facecolor"],
                markersize=12,
                markeredgecolor=spec["edgecolor"],
                markeredgewidth=0.3,
                alpha=spec["alpha"],
            )
            handles.append(h)
            labels.append(str(spec["label"]))

        # Use settings from _label_settings, with parameter overrides
        if ncol is None:
            ncol = self._label_settings["legend_ncol"]
        if frameon is None:
            frameon = self._label_settings["legend_frameon"]
        if markerscale is None:
            markerscale = self._label_settings["legend_markerscale"]
        if handletextpad is None:
            handletextpad = self._label_settings["legend_handletextpad"]
        if labelspacing is None:
            labelspacing = self._label_settings["legend_labelspacing"]
        if loc is None:
            loc = "center"
        if figsize is None:
            figsize = (3, 2)

        # Create new figure for legend only
        legend_fig, legend_ax = plt.subplots(figsize=figsize, dpi=dpi or self.dpi)
        legend_ax.axis("off")

        # Create legend with optional spacing parameters
        legend_kwargs = {
            "loc": loc,
            "frameon": frameon,
            "ncol": ncol,
            "markerscale": markerscale,
        }
        if handletextpad is not None:
            legend_kwargs["handletextpad"] = handletextpad
        if labelspacing is not None:
            legend_kwargs["labelspacing"] = labelspacing

        legend_ax.legend(handles, labels, **legend_kwargs)

        # Save
        legend_fig.tight_layout()
        legend_fig.savefig(
            filepath,
            dpi=dpi or self.dpi,
            bbox_inches=bbox_inches,
            transparent=transparent,
            **kwargs,
        )
        plt.close(legend_fig)
        print(f"Legend saved to: {filepath}")

    def save_colorbar(
        self,
        filepath: str,
        figsize: Optional[Tuple[float, float]] = None,
        orientation: Optional[str] = None,
        label: Optional[str] = None,
        shrink: Optional[float] = None,
        aspect: Optional[float] = None,
        n_ticks: Optional[int] = None,
        dpi: Optional[int] = None,
        bbox_inches: str = "tight",
        transparent: bool = True,
        **kwargs,
    ):
        """
        Save only the colorbar as a standalone image.

        Uses colorbar settings from set_colorbar() and directly reads from _value_settings.

        Parameters
        ----------
        filepath : str
            Output file path (supports .png, .pdf, .svg, .jpg, etc.)
        figsize : tuple, optional
            Figure size for the colorbar. If None, uses (6, 1) for horizontal or (1, 6) for vertical
        orientation : str, optional
            Colorbar orientation ('vertical' or 'horizontal'). If None, uses _value_settings['colorbar_orientation']
        label : str, optional
            Colorbar label. If None, uses _value_settings['colorbar_label']
        shrink : float, optional
            Shrink factor for colorbar. If None, uses _value_settings['colorbar_shrink']
        aspect : float, optional
            Length-to-width ratio. If None, uses _value_settings['colorbar_aspect']
        n_ticks : int, optional
            Number of ticks. If None, uses _value_settings['colorbar_n_ticks']
        dpi : int, optional
            Resolution. If None, uses the plot's dpi
        bbox_inches : str, default='tight'
            Bounding box settings
        transparent : bool, default=True
            Whether to use transparent background
        **kwargs
            Additional arguments passed to plt.savefig

        Examples
        --------
        >>> plot = ScatterPlot(coords).with_values(values, cmap='coolwarm')
        >>> plot.set_colorbar(label='Expression Level', orientation='horizontal', aspect=10)
        >>> plot.save_colorbar('colorbar.svg')  # Uses settings from set_colorbar
        """
        # Check if we're in values mode
        if self.mode != "values":
            raise ValueError(
                "save_colorbar() only works with values mode. Call with_values() first."
            )

        # Get colorbar settings
        if orientation is None:
            orientation = self._value_settings["colorbar_orientation"]
        if label is None:
            label = self._value_settings["colorbar_label"]
        if shrink is None:
            shrink = self._value_settings["colorbar_shrink"]
        if aspect is None:
            aspect = self._value_settings["colorbar_aspect"]
        if n_ticks is None:
            n_ticks = self._value_settings["colorbar_n_ticks"]

        # Get colormap and value range
        cmap = self._value_settings["cmap"]
        vmin = self._value_settings["vmin"]
        vmax = self._value_settings["vmax"]

        # Use actual data range if vmin/vmax not set
        if vmin is None:
            vmin = np.nanmin(self.values)
        if vmax is None:
            vmax = np.nanmax(self.values)

        # Set default figsize based on orientation
        if figsize is None:
            if orientation == "horizontal":
                figsize = (6, 1)
            else:
                figsize = (1, 6)

        # Create new figure for colorbar only
        colorbar_fig, colorbar_ax = plt.subplots(figsize=figsize, dpi=dpi or self.dpi)
        colorbar_ax.axis("off")

        # Create a ScalarMappable for the colorbar
        import matplotlib.cm as cm
        from matplotlib.colors import Normalize

        norm = Normalize(vmin=vmin, vmax=vmax)
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        # Create colorbar
        cbar = colorbar_fig.colorbar(
            sm,
            ax=colorbar_ax,
            orientation=orientation,
            shrink=shrink,
            aspect=aspect,
        )

        # Set tick count if specified
        if n_ticks is not None:
            import matplotlib.ticker as ticker

            cbar.locator = ticker.MaxNLocator(nbins=n_ticks)
            cbar.update_ticks()

        # Set label if provided
        if label is not None:
            if orientation == "horizontal":
                cbar.set_label(label, rotation=0, ha="center")
            else:
                cbar.set_label(label, rotation=90, va="bottom")

        # Save
        colorbar_fig.tight_layout()
        colorbar_fig.savefig(
            filepath,
            dpi=dpi or self.dpi,
            bbox_inches=bbox_inches,
            transparent=transparent,
            **kwargs,
        )
        plt.close(colorbar_fig)
        print(f"Colorbar saved to: {filepath}")
