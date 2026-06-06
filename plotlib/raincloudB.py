"""Grouped raincloud plot with optional comparison brackets."""

from typing import Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.transforms import blended_transform_factory
import numpy as np

from .base import BasePlot

DEFAULT_GROUPED_RAINCLOUD_COLORS = [
    "#2f77b4",
    "#5b56b3",
    "#c990a2",
    "#4ca36a",
    "#b6a55b",
]


def _rgb_to_hex(rgb: Tuple[float, float, float]) -> str:
    values = [max(0, min(255, round(channel * 255))) for channel in rgb]
    return "#{:02x}{:02x}{:02x}".format(*values)


def _blend_with_white(color: str, amount: float) -> str:
    red, green, blue = to_rgb(color)
    return _rgb_to_hex(
        (
            red + (1 - red) * amount,
            green + (1 - green) * amount,
            blue + (1 - blue) * amount,
        )
    )


class RaincloudPlotB(BasePlot):
    """
    Grouped raincloud plot for condition comparisons.

    Each group is displayed as a compact set of condition rainclouds,
    combining jittered points, a violin density, and a box plot. Optional
    significance brackets can be drawn above each group.

    Optionally supports:
    - Two or more condition labels per group
    - Per-group colors with automatic condition color variants
    - Jittered raw points, transparent violins, and compact box plots
    - Significance brackets such as ``*``, ``**``, and ``***``

    Examples
    --------
    Basic usage:

    >>> data = {
    ...     'Metric A': {'Control': np.random.normal(4, 1, 50),
    ...                  'Treatment': np.random.normal(2, 0.4, 50)},
    ...     'Metric B': {'Control': np.random.normal(8, 3, 50),
    ...                  'Treatment': np.random.normal(3, 1, 50)},
    ... }
    >>> plot = RaincloudPlotB(data, conditions=['Control', 'Treatment'])
    >>> plot.show()

    With significance brackets:

    >>> plot = (RaincloudPlotB(data, conditions=['Control', 'Treatment'])
    ...         .set_significance({'Metric A': '***', 'Metric B': '**'})
    ...         .set_axes(ylabel='Value'))
    >>> plot.save('raincloudB.svg')
    """

    def __init__(
        self,
        data: Dict[str, Dict[str, Union[np.ndarray, Sequence[float]]]],
        groups: Optional[Sequence[str]] = None,
        conditions: Optional[Sequence[str]] = None,
        figsize: Tuple[float, float] = (9, 4),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
        random_state: int = 42,
    ):
        """
        Initialize RaincloudPlotB.

        Parameters
        ----------
        data : dict
            Nested mapping of ``group -> condition -> numeric values``.
        groups : sequence of str, optional
            Group order. Defaults to insertion order from ``data``.
        conditions : sequence of str, optional
            Condition order within each group. Defaults to condition order
            from the first group.
        figsize : tuple, default=(9, 4)
            Figure size (width, height).
        dpi : int, default=300
            Resolution.
        ax : plt.Axes, optional
            Existing axes to draw on.
        random_state : int, default=42
            Seed for deterministic point jitter.
        """
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)

        if not data:
            raise ValueError("data must not be empty")

        self.groups = list(groups) if groups is not None else list(data.keys())
        if conditions is None:
            first_group = self.groups[0]
            conditions = list(data[first_group].keys())
        self.conditions = list(conditions)

        self.grouped_data = {}
        for group in self.groups:
            if group not in data:
                raise ValueError(f"data missing group: {group}")
            self.grouped_data[group] = {}
            for condition in self.conditions:
                if condition not in data[group]:
                    raise ValueError(f"data[{group!r}] missing condition: {condition}")
                values = np.asarray(data[group][condition], dtype=float)
                values = values[np.isfinite(values)]
                if values.ndim != 1:
                    raise ValueError("all condition values must be 1D")
                if len(values) == 0:
                    raise ValueError(f"data[{group!r}][{condition!r}] is empty")
                self.grouped_data[group][condition] = values

        self.n_groups = len(self.groups)
        self.n_conditions = len(self.conditions)
        self.random_state = random_state
        self.palette = None
        self.condition_palette = None
        self.significance = {}

        self._layout = {
            "group_spacing": 1.8,
            "condition_spacing": 0.38,
        }

        self._style = {
            "violin_width": 0.34,
            "box_width": 0.18,
            "point_size": 18,
            "point_alpha": 0.35,
            "violin_alpha": 0.30,
            "box_alpha": 0.50,
            "jitter": 0.045,
            "linewidth": 1.2,
            "median_linewidth": 1.4,
            "edgecolor": "#333333",
            "layer_order": ("violin", "points", "box"),
        }

        self._axes_settings = {
            "title": "",
            "ylabel": "Value",
            "xlabel": "",
            "ylim": None,
            "yticks": None,
            "axis_labelsize": 12,
            "tick_labelsize": 11,
            "x_tick_labelsize": None,
            "y_tick_labelsize": None,
            "title_size": 14,
            "show_grid": True,
            "grid_alpha": 0.35,
            "show_top_right_spines": False,
        }

        self._significance_settings = {
            "show": True,
            "y": None,
            "height": 0.35,
            "text_offset": 0.12,
            "fontsize": 11,
            "linewidth": 0.8,
            "color": "black",
        }

        self._panel_axes_settings = {
            "show": False,
            "show_x_axis": True,
            "show_x_ticks": True,
            "show_y_tick_lines": True,
            "color": "#333333",
            "linewidth": 1.0,
            "tick_linewidth": None,
            "x_padding": None,
            "x_tick_length": 0.025,
            "y_tick_length": None,
            "show_zero_tick_line": False,
        }

    def set_palette(self, palette: Dict[str, str]) -> "RaincloudPlotB":
        """
        Set base colors for groups.

        Parameters
        ----------
        palette : dict
            Mapping from group label to color.

        Returns
        -------
        self : RaincloudPlotB
            For method chaining.
        """
        missing = set(self.groups) - set(palette.keys())
        if missing:
            raise ValueError(f"palette missing colors for groups: {missing}")
        self.palette = palette
        return self

    def set_condition_palette(self, palette: Dict[str, str]) -> "RaincloudPlotB":
        """
        Set explicit colors for conditions.

        Parameters
        ----------
        palette : dict
            Mapping from condition label to color. When provided, condition
            colors override automatic variants of group colors.

        Returns
        -------
        self : RaincloudPlotB
            For method chaining.
        """
        missing = set(self.conditions) - set(palette.keys())
        if missing:
            raise ValueError(f"palette missing colors for conditions: {missing}")
        self.condition_palette = palette
        return self

    def set_style(
        self,
        violin_width: Optional[float] = None,
        box_width: Optional[float] = None,
        point_size: Optional[float] = None,
        point_alpha: Optional[float] = None,
        violin_alpha: Optional[float] = None,
        box_alpha: Optional[float] = None,
        jitter: Optional[float] = None,
        linewidth: Optional[float] = None,
        median_linewidth: Optional[float] = None,
        edgecolor: Optional[str] = None,
        group_spacing: Optional[float] = None,
        condition_spacing: Optional[float] = None,
        layer_order: Optional[Sequence[str]] = None,
    ) -> "RaincloudPlotB":
        """
        Configure raincloud element style and horizontal spacing.

        Returns
        -------
        self : RaincloudPlotB
            For method chaining.
        """
        updates = {
            "violin_width": violin_width,
            "box_width": box_width,
            "point_size": point_size,
            "point_alpha": point_alpha,
            "violin_alpha": violin_alpha,
            "box_alpha": box_alpha,
            "jitter": jitter,
            "linewidth": linewidth,
            "median_linewidth": median_linewidth,
            "edgecolor": edgecolor,
        }
        for key, value in updates.items():
            if value is not None:
                self._style[key] = value
        if group_spacing is not None:
            self._layout["group_spacing"] = group_spacing
        if condition_spacing is not None:
            self._layout["condition_spacing"] = condition_spacing
        if layer_order is not None:
            normalized_order = tuple(layer_order)
            expected_layers = {"violin", "points", "box"}
            if set(normalized_order) != expected_layers or len(normalized_order) != 3:
                raise ValueError(
                    "layer_order must contain exactly: 'violin', 'points', 'box'"
                )
            self._style["layer_order"] = normalized_order
        return self

    def set_axes(
        self,
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylim: Optional[Tuple[float, float]] = None,
        yticks: Optional[Sequence[float]] = None,
        axis_labelsize: Optional[int] = None,
        tick_labelsize: Optional[int] = None,
        x_tick_labelsize: Optional[int] = None,
        y_tick_labelsize: Optional[int] = None,
        title_size: Optional[int] = None,
        show_grid: Optional[bool] = None,
        grid_alpha: Optional[float] = None,
        show_top_right_spines: Optional[bool] = None,
    ) -> "RaincloudPlotB":
        """
        Configure axes appearance.

        Returns
        -------
        self : RaincloudPlotB
            For method chaining.
        """
        updates = {
            "title": title,
            "ylabel": ylabel,
            "xlabel": xlabel,
            "ylim": ylim,
            "yticks": yticks,
            "axis_labelsize": axis_labelsize,
            "tick_labelsize": tick_labelsize,
            "x_tick_labelsize": x_tick_labelsize,
            "y_tick_labelsize": y_tick_labelsize,
            "title_size": title_size,
            "show_grid": show_grid,
            "grid_alpha": grid_alpha,
            "show_top_right_spines": show_top_right_spines,
        }
        for key, value in updates.items():
            if value is not None:
                self._axes_settings[key] = value
        return self

    def set_significance(
        self,
        significance: Dict[str, str],
        y: Optional[Union[float, Dict[str, float]]] = None,
        height: Optional[float] = None,
        text_offset: Optional[float] = None,
        fontsize: Optional[int] = None,
        linewidth: Optional[float] = None,
        color: Optional[str] = None,
        show: Optional[bool] = None,
    ) -> "RaincloudPlotB":
        """
        Set significance labels for brackets above each group.

        Parameters
        ----------
        significance : dict
            Mapping from group label to text such as ``"*"``, ``"**"``,
            or ``"***"``.
        y : float or dict, optional
            Shared bracket baseline, or per-group baseline.

        Returns
        -------
        self : RaincloudPlotB
            For method chaining.
        """
        self.significance = dict(significance)
        if y is not None:
            self._significance_settings["y"] = y
        if height is not None:
            self._significance_settings["height"] = height
        if text_offset is not None:
            self._significance_settings["text_offset"] = text_offset
        if fontsize is not None:
            self._significance_settings["fontsize"] = fontsize
        if linewidth is not None:
            self._significance_settings["linewidth"] = linewidth
        if color is not None:
            self._significance_settings["color"] = color
        if show is not None:
            self._significance_settings["show"] = show
        return self

    def set_group_panel_axes(
        self,
        show: bool = True,
        show_x_axis: Optional[bool] = None,
        show_x_ticks: Optional[bool] = None,
        show_y_tick_lines: Optional[bool] = None,
        color: Optional[str] = None,
        linewidth: Optional[float] = None,
        tick_linewidth: Optional[float] = None,
        x_padding: Optional[float] = None,
        x_tick_length: Optional[float] = None,
        y_tick_length: Optional[float] = None,
        show_zero_tick_line: Optional[bool] = None,
    ) -> "RaincloudPlotB":
        """
        Draw separated axis guides for each group.

        Parameters
        ----------
        show : bool, default=True
            Whether to draw group-level panel axes.
        show_x_axis : bool, optional
            Draw a short bottom x-axis line under each group.
        show_x_ticks : bool, optional
            Draw short vertical ticks above each x tick label.
        show_y_tick_lines : bool, optional
            Draw short horizontal y tick separators between adjacent groups.
        color : str, optional
            Axis guide color.
        linewidth : float, optional
            Bottom x-axis line width.
        tick_linewidth : float, optional
            Y tick guide line width. Defaults to ``linewidth``.
        x_padding : float, optional
            Horizontal padding added to each group x-axis line.
        x_tick_length : float, optional
            Downward x tick length as a fraction of axes height.
        y_tick_length : float, optional
            Length of each y tick separator in x-axis data units.
        show_zero_tick_line : bool, optional
            Whether to draw a separator at y=0.

        Returns
        -------
        self : RaincloudPlotB
            For method chaining.
        """
        self._panel_axes_settings["show"] = show
        updates = {
            "show_x_axis": show_x_axis,
            "show_x_ticks": show_x_ticks,
            "show_y_tick_lines": show_y_tick_lines,
            "color": color,
            "linewidth": linewidth,
            "tick_linewidth": tick_linewidth,
            "x_padding": x_padding,
            "x_tick_length": x_tick_length,
            "y_tick_length": y_tick_length,
            "show_zero_tick_line": show_zero_tick_line,
        }
        for key, value in updates.items():
            if value is not None:
                self._panel_axes_settings[key] = value
        return self

    def _default_palette(self) -> Dict[str, str]:
        colors = DEFAULT_GROUPED_RAINCLOUD_COLORS * (
            self.n_groups // len(DEFAULT_GROUPED_RAINCLOUD_COLORS) + 1
        )
        return {group: colors[i] for i, group in enumerate(self.groups)}

    def _positions(self) -> Dict[Tuple[str, str], float]:
        positions = {}
        offsets = (
            np.arange(self.n_conditions) - (self.n_conditions - 1) / 2
        ) * self._layout["condition_spacing"]
        for group_index, group in enumerate(self.groups):
            center = group_index * self._layout["group_spacing"]
            for condition, offset in zip(self.conditions, offsets):
                positions[(group, condition)] = center + offset
        return positions

    def _condition_color(
        self, group_color: str, condition: str, condition_index: int
    ) -> str:
        if self.condition_palette is not None:
            return self.condition_palette[condition]
        if self.n_conditions <= 1:
            return group_color
        if condition_index == 0:
            return group_color

        blend_amounts = np.linspace(0.35, 0.70, self.n_conditions - 1)
        return _blend_with_white(group_color, float(blend_amounts[condition_index - 1]))

    def _layer_zorders(self) -> Dict[str, int]:
        return {
            layer: index + 1 for index, layer in enumerate(self._style["layer_order"])
        }

    def _draw_violin(self, values: np.ndarray, position: float, color: str):
        zorders = self._layer_zorders()
        violin = self.ax.violinplot(
            [values],
            positions=[position],
            widths=self._style["violin_width"],
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body in violin["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(self._style["edgecolor"])
            body.set_alpha(self._style["violin_alpha"])
            body.set_linewidth(self._style["linewidth"])
            body.set_zorder(zorders["violin"])

    def _draw_box(self, values: np.ndarray, position: float, color: str):
        zorders = self._layer_zorders()
        box = self.ax.boxplot(
            [values],
            positions=[position],
            widths=self._style["box_width"],
            patch_artist=True,
            showfliers=False,
            notch=True,
            medianprops={
                "color": self._style["edgecolor"],
                "linewidth": self._style["median_linewidth"],
            },
            boxprops={
                "facecolor": color,
                "edgecolor": self._style["edgecolor"],
                "linewidth": self._style["linewidth"],
                "alpha": self._style["box_alpha"],
            },
            whiskerprops={
                "color": self._style["edgecolor"],
                "linewidth": self._style["linewidth"],
            },
            capprops={
                "color": self._style["edgecolor"],
                "linewidth": self._style["linewidth"],
            },
        )
        for artists in box.values():
            for artist in artists:
                artist.set_zorder(zorders["box"])

    def _draw_points(
        self,
        values: np.ndarray,
        position: float,
        color: str,
        seed_offset: int,
    ):
        zorders = self._layer_zorders()
        rng = np.random.default_rng(self.random_state + seed_offset)
        jitter = rng.normal(0, self._style["jitter"], len(values))
        self.ax.scatter(
            position + jitter,
            values,
            s=self._style["point_size"],
            color=color,
            alpha=self._style["point_alpha"],
            edgecolor="none",
            zorder=zorders["points"],
        )

    def _bracket_y(self, group: str, values: Sequence[np.ndarray]) -> float:
        y_setting = self._significance_settings["y"]
        if isinstance(y_setting, dict):
            return y_setting[group]
        if y_setting is not None:
            return y_setting
        all_values = np.concatenate(values)
        y_min = float(np.nanmin(all_values))
        y_max = float(np.nanmax(all_values))
        return y_max + 0.08 * max(y_max - y_min, 1.0)

    def _draw_significance(self, positions: Dict[Tuple[str, str], float]):
        if not self._significance_settings["show"] or not self.significance:
            return

        for group in self.groups:
            label = self.significance.get(group)
            if not label:
                continue
            x1 = positions[(group, self.conditions[0])]
            x2 = positions[(group, self.conditions[-1])]
            values = [
                self.grouped_data[group][condition] for condition in self.conditions
            ]
            y = self._bracket_y(group, values)
            h = self._significance_settings["height"]
            color = self._significance_settings["color"]
            self.ax.plot(
                [x1, x1, x2, x2],
                [y, y + h, y + h, y],
                color=color,
                linewidth=self._significance_settings["linewidth"],
                clip_on=False,
            )
            self.ax.text(
                (x1 + x2) / 2,
                y + h + self._significance_settings["text_offset"],
                label,
                ha="center",
                va="bottom",
                fontsize=self._significance_settings["fontsize"],
                fontweight="bold",
                color=color,
                clip_on=False,
            )

    def _group_bounds(
        self, positions: Dict[Tuple[str, str], float]
    ) -> Dict[str, Tuple[float, float]]:
        padding = self._panel_axes_settings["x_padding"]
        if padding is None:
            padding = self._layout["condition_spacing"] * 0.55

        bounds = {}
        for group in self.groups:
            group_positions = [
                positions[(group, condition)] for condition in self.conditions
            ]
            bounds[group] = (
                min(group_positions) - padding,
                max(group_positions) + padding,
            )
        return bounds

    def _group_centers(
        self, positions: Dict[Tuple[str, str], float]
    ) -> Dict[str, float]:
        centers = {}
        for group in self.groups:
            group_positions = [
                positions[(group, condition)] for condition in self.conditions
            ]
            centers[group] = float(np.mean(group_positions))
        return centers

    def _draw_group_panel_axes(self, positions: Dict[Tuple[str, str], float]):
        settings = self._panel_axes_settings
        if not settings["show"]:
            return

        bounds = self._group_bounds(positions)
        color = settings["color"]
        linewidth = settings["linewidth"]
        tick_linewidth = settings["tick_linewidth"]
        if tick_linewidth is None:
            tick_linewidth = linewidth

        if settings["show_x_axis"]:
            xaxis_transform = blended_transform_factory(
                self.ax.transData, self.ax.transAxes
            )
            for group_index, group in enumerate(self.groups):
                x1, x2 = bounds[group]
                if group_index == 0:
                    x1 = self.ax.get_xlim()[0]
                self.ax.plot(
                    [x1, x2],
                    [0, 0],
                    color=color,
                    linewidth=linewidth,
                    transform=xaxis_transform,
                    clip_on=False,
                    zorder=4,
                )

        if settings["show_x_ticks"]:
            tick_length = settings["x_tick_length"]
            xaxis_transform = blended_transform_factory(
                self.ax.transData, self.ax.transAxes
            )
            for group in self.groups:
                for condition in self.conditions:
                    position = positions[(group, condition)]
                    self.ax.plot(
                        [position, position],
                        [0, -tick_length],
                        color=color,
                        linewidth=tick_linewidth,
                        transform=xaxis_transform,
                        solid_capstyle="butt",
                        clip_on=False,
                        zorder=4,
                    )

        if settings["show_y_tick_lines"]:
            tick_length = settings["y_tick_length"]
            if tick_length is None:
                tick_length = self._layout["condition_spacing"] * 0.28
            centers = self._group_centers(positions)
            separator_positions = [
                (centers[left_group] + centers[right_group]) / 2
                for left_group, right_group in zip(self.groups[:-1], self.groups[1:])
            ]
            y_min, y_max = self.ax.get_ylim()
            yticks = [
                tick
                for tick in self.ax.get_yticks()
                if y_min <= tick <= y_max
                and (settings["show_zero_tick_line"] or not np.isclose(tick, 0))
            ]
            for separator in separator_positions:
                x1 = separator - tick_length / 2
                x2 = separator + tick_length / 2
                for tick in yticks:
                    self.ax.plot(
                        [x1, x2],
                        [tick, tick],
                        color=color,
                        linewidth=tick_linewidth,
                        solid_capstyle="butt",
                        clip_on=False,
                        zorder=4,
                    )

    def plot(self, return_ax: bool = False):
        """
        Generate the grouped raincloud plot.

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

        if self.palette is None:
            self.palette = self._default_palette()

        positions = self._positions()
        for group_index, group in enumerate(self.groups):
            group_color = self.palette[group]
            for condition_index, condition in enumerate(self.conditions):
                values = self.grouped_data[group][condition]
                position = positions[(group, condition)]
                color = self._condition_color(group_color, condition, condition_index)
                seed_offset = group_index * self.n_conditions + condition_index

                self._draw_violin(values, position, color)
                self._draw_points(values, position, color, seed_offset)
                self._draw_box(values, position, color)

        self._draw_significance(positions)

        xticks = [
            positions[(group, condition)]
            for group in self.groups
            for condition in self.conditions
        ]
        xticklabels = [
            condition for _group in self.groups for condition in self.conditions
        ]
        x_tick_labelsize = self._axes_settings["x_tick_labelsize"]
        if x_tick_labelsize is None:
            x_tick_labelsize = self._axes_settings["tick_labelsize"]
        y_tick_labelsize = self._axes_settings["y_tick_labelsize"]
        if y_tick_labelsize is None:
            y_tick_labelsize = self._axes_settings["tick_labelsize"]

        self.ax.set_xticks(xticks)
        self.ax.set_xticklabels(
            xticklabels,
            fontsize=x_tick_labelsize,
        )

        self.ax.set_xlabel(
            self._axes_settings["xlabel"],
            fontsize=self._axes_settings["axis_labelsize"],
        )
        self.ax.set_ylabel(
            self._axes_settings["ylabel"],
            fontsize=self._axes_settings["axis_labelsize"],
        )
        self.ax.set_title(
            self._axes_settings["title"],
            fontsize=self._axes_settings["title_size"],
            pad=12,
        )

        if self._axes_settings["ylim"] is not None:
            self.ax.set_ylim(self._axes_settings["ylim"])
        if self._axes_settings["yticks"] is not None:
            self.ax.set_yticks(self._axes_settings["yticks"])

        self.ax.tick_params(axis="y", labelsize=y_tick_labelsize)
        self.ax.tick_params(axis="x", length=0)

        if self._axes_settings["show_grid"]:
            self.ax.grid(
                axis="y",
                linestyle="--",
                alpha=self._axes_settings["grid_alpha"],
                linewidth=0.8,
            )
            self.ax.set_axisbelow(True)

        if not self._axes_settings["show_top_right_spines"]:
            self.ax.spines["top"].set_visible(False)
            self.ax.spines["right"].set_visible(False)
        self.ax.spines["left"].set_linewidth(1.0)
        self.ax.spines["bottom"].set_linewidth(1.0)

        x_min = min(xticks) - self._layout["condition_spacing"]
        x_max = max(xticks) + self._layout["condition_spacing"]
        self.ax.set_xlim(x_min, x_max)

        if self._panel_axes_settings["show"]:
            self.ax.spines["bottom"].set_visible(False)
            self._draw_group_panel_axes(positions)

        self._apply_tight_layout()
        return self.ax if return_ax else self.fig
