"""Heatmap plot with optional pill-shaped cells and CSV input support."""

import csv
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

from .base import BasePlot


DEFAULT_HEATMAP_COLORS = ["#FF8DA1", "#FFFFFF", "#6AB5E2"]


class HeatmapPlot(BasePlot):
    """
    Publication-style heatmap for correlation-style matrices.

    Each cell is drawn as a rounded rectangle by default, with optional
    annotations and significance markers. Data can be supplied directly
    as a 2D array or loaded from a CSV file.

    Optionally supports:
    - CSV input with a header row and row labels in the first column
    - Rounded "pill" cells or plain rectangular cells
    - Numeric annotations with optional significance suffixes
    - A configurable diverging colorbar

    Examples
    --------
    Basic usage:

    >>> data = np.array([[0.1, -0.2], [0.3, 0.4]])
    >>> plot = HeatmapPlot(data, x_labels=['A', 'B'], y_labels=['LDA', 'PC1'])
    >>> plot.show()

    With CSV input:

    >>> plot = (HeatmapPlot(csv_path='pair_manual_corr_r.csv')
    ...         .set_axes(title='Correlation Heatmap', ylabel='Descriptors'))
    >>> plot.save('heatmap.png')

    With p-values:

    >>> plot = HeatmapPlot(csv_path='pair_manual_corr_r.csv',
    ...                    pvalue_csv_path='pair_manual_corr_p.csv')
    >>> plot.show()
    """

    def __init__(
        self,
        data: Optional[Union[np.ndarray, Sequence[Sequence[float]], str, Path]] = None,
        x_labels: Optional[Sequence[str]] = None,
        y_labels: Optional[Sequence[str]] = None,
        sig_matrix: Optional[Sequence[Sequence[Any]]] = None,
        pvalues: Optional[Sequence[Sequence[float]]] = None,
        csv_path: Optional[Union[str, Path]] = None,
        pvalue_csv_path: Optional[Union[str, Path]] = None,
        figsize: Tuple[float, float] = (12, 6),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
        origin: str = "upper",
    ):
        """
        Initialize HeatmapPlot.

        Parameters
        ----------
        data : array-like or str/path, optional
            2D numeric matrix to render, or a CSV path. If a path is given
            here, ``csv_path`` should be left as None.
        x_labels : sequence of str, optional
            Labels for columns. If omitted, uses CSV header (when available)
            or generated numeric labels.
        y_labels : sequence of str, optional
            Labels for rows. If omitted, uses CSV first column (when available)
            or generated numeric labels.
        sig_matrix : array-like, optional
            Same shape as ``data``. Each value is appended to the numeric
            annotation (for example significance stars).
        pvalues : array-like, optional
            Same shape as ``data``. Converted to significance stars using
            standard thresholds (***, **, *).
        csv_path : str or Path, optional
            Path to a CSV file containing heatmap data.
        pvalue_csv_path : str or Path, optional
            Path to a CSV file with p-values matching ``csv_path``.
        figsize : tuple, default=(12, 6)
            Figure size (width, height).
        dpi : int, default=300
            Resolution.
        ax : plt.Axes, optional
            Existing axes to draw on.
        origin : {"upper", "lower"}, default="upper"
            Row display direction. ``"upper"`` shows the first row on top.
        """
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)

        if data is not None and csv_path is not None:
            raise ValueError("Provide either data or csv_path, not both.")

        if isinstance(data, (str, Path)) and csv_path is None:
            csv_path = data
            data = None

        if csv_path is not None:
            data, x_labels, y_labels = self._load_csv(csv_path, x_labels, y_labels)
            if pvalue_csv_path is None:
                inferred = self._infer_pvalue_csv_path(csv_path)
                if inferred is not None and inferred.exists():
                    pvalue_csv_path = inferred

        if data is None:
            raise ValueError("data or csv_path must be provided.")

        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 2:
            raise ValueError(f"data must be 2D, got shape {self.data.shape}")

        self.n_rows, self.n_cols = self.data.shape
        self.x_labels = (
            list(x_labels) if x_labels is not None else [str(i) for i in range(self.n_cols)]
        )
        self.y_labels = (
            list(y_labels) if y_labels is not None else [str(i) for i in range(self.n_rows)]
        )

        if len(self.x_labels) != self.n_cols:
            raise ValueError(
                f"x_labels length {len(self.x_labels)} != data columns {self.n_cols}"
            )
        if len(self.y_labels) != self.n_rows:
            raise ValueError(
                f"y_labels length {len(self.y_labels)} != data rows {self.n_rows}"
            )

        self.sig_matrix = None
        if sig_matrix is not None:
            self.sig_matrix = np.asarray(sig_matrix, dtype=object)
            if self.sig_matrix.shape != self.data.shape:
                raise ValueError(
                    f"sig_matrix shape {self.sig_matrix.shape} != data shape {self.data.shape}"
                )
        else:
            self.sig_matrix = None

        self.pvalue_matrix = None
        if pvalues is not None:
            self.pvalue_matrix = np.asarray(pvalues, dtype=float)
        elif pvalue_csv_path is not None:
            self.pvalue_matrix, pvalue_x_labels, pvalue_y_labels = self._load_csv(
                pvalue_csv_path, None, None
            )
            if pvalue_x_labels != self.x_labels or pvalue_y_labels != self.y_labels:
                raise ValueError("pvalue_csv_path labels must match the heatmap labels")

        if self.pvalue_matrix is not None and self.pvalue_matrix.shape != self.data.shape:
            raise ValueError(
                f"pvalue matrix shape {self.pvalue_matrix.shape} != data shape {self.data.shape}"
            )

        if origin not in {"upper", "lower"}:
            raise ValueError("origin must be 'upper' or 'lower'")
        self.origin = origin

        self._matrix_settings = {
            "cmap": LinearSegmentedColormap.from_list(
                "pink_blue", DEFAULT_HEATMAP_COLORS
            ),
            "vmin": -1.0,
            "vmax": 1.0,
        }

        self._cell_settings = {
            "shape": "pill",
            "width": 0.92,
            "height": 0.92,
            "rounding_size": 0.22,
            "edgecolor": "none",
            "linewidth": 0.0,
            "alpha": 1.0,
        }

        self._annotation_settings = {
            "show": True,
            "fmt": ".2f",
            "fontsize": 10,
            "color": "#333333",
            "show_sig": True,
            "sig_fontsize": 8,
            "value_y_offset": 0.0,
            "sig_y_offset": -0.18,
        }

        self._axes_settings = {
            "title": None,
            "xlabel": "",
            "ylabel": "",
            "tick_rotation": 45,
            "axis_labelsize": 13,
            "tick_labelsize": 11,
            "title_size": 15,
            "yaxis_side": "right",
            "spine_visible": False,
        }

        self._colorbar_settings = {
            "show": True,
            "label": "Correlation Coefficient",
            "ticks": [-1.0, -0.5, 0.0, 0.5, 1.0],
            "fraction": 0.03,
            "pad": 0.08,
            "aspect": 25,
        }

    @staticmethod
    def _load_csv(
        csv_path: Union[str, Path],
        x_labels: Optional[Sequence[str]],
        y_labels: Optional[Sequence[str]],
    ) -> Tuple[np.ndarray, Optional[List[str]], Optional[List[str]]]:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.reader(handle) if row]

        if not rows:
            raise ValueError(f"CSV file is empty: {path}")

        parsed_x = list(x_labels) if x_labels is not None else None
        parsed_y = list(y_labels) if y_labels is not None else None

        has_header = len(rows[0]) > 1 and not HeatmapPlot._is_float(rows[0][0])
        if has_header:
            inferred_x = [cell.strip() for cell in rows[0][1:]]
            data_rows = rows[1:]
            inferred_y = [row[0].strip() for row in data_rows]
            matrix = [row[1:] for row in data_rows]
            if parsed_x is None:
                parsed_x = inferred_x
            if parsed_y is None:
                parsed_y = inferred_y
        else:
            matrix = rows

        data = np.asarray(matrix, dtype=float)
        if data.ndim != 2:
            raise ValueError(f"CSV data must be 2D, got shape {data.shape}")

        if parsed_x is None:
            parsed_x = [str(i) for i in range(data.shape[1])]
        if parsed_y is None:
            parsed_y = [str(i) for i in range(data.shape[0])]

        return data, parsed_x, parsed_y

    @staticmethod
    def _is_float(value: Any) -> bool:
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _infer_pvalue_csv_path(csv_path: Union[str, Path]) -> Optional[Path]:
        path = Path(csv_path)
        stem = path.stem
        if stem.endswith("_r"):
            return path.with_name(f"{stem[:-2]}_p{path.suffix}")
        if stem.endswith("r"):
            return path.with_name(f"{stem[:-1]}p{path.suffix}")
        return path.with_name(f"{stem}_p{path.suffix}")

    def set_colormap(
        self,
        cmap: Optional[Union[str, LinearSegmentedColormap]] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> "HeatmapPlot":
        if cmap is not None:
            self._matrix_settings["cmap"] = cmap
        if vmin is not None:
            self._matrix_settings["vmin"] = vmin
        if vmax is not None:
            self._matrix_settings["vmax"] = vmax
        return self

    def set_cells(
        self,
        shape: Optional[str] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        rounding_size: Optional[float] = None,
        edgecolor: Optional[str] = None,
        linewidth: Optional[float] = None,
        alpha: Optional[float] = None,
    ) -> "HeatmapPlot":
        if shape is not None:
            self._cell_settings["shape"] = shape
        if width is not None:
            self._cell_settings["width"] = width
        if height is not None:
            self._cell_settings["height"] = height
        if rounding_size is not None:
            self._cell_settings["rounding_size"] = rounding_size
        if edgecolor is not None:
            self._cell_settings["edgecolor"] = edgecolor
        if linewidth is not None:
            self._cell_settings["linewidth"] = linewidth
        if alpha is not None:
            self._cell_settings["alpha"] = alpha
        return self

    def set_annotations(
        self,
        show: Optional[bool] = None,
        fmt: Optional[str] = None,
        fontsize: Optional[float] = None,
        color: Optional[str] = None,
        show_sig: Optional[bool] = None,
        sig_fontsize: Optional[float] = None,
        value_y_offset: Optional[float] = None,
        sig_y_offset: Optional[float] = None,
        sig_offset: Optional[float] = None,
    ) -> "HeatmapPlot":
        if show is not None:
            self._annotation_settings["show"] = show
        if fmt is not None:
            self._annotation_settings["fmt"] = fmt
        if fontsize is not None:
            self._annotation_settings["fontsize"] = fontsize
        if color is not None:
            self._annotation_settings["color"] = color
        if show_sig is not None:
            self._annotation_settings["show_sig"] = show_sig
        if sig_fontsize is not None:
            self._annotation_settings["sig_fontsize"] = sig_fontsize
        if value_y_offset is not None:
            self._annotation_settings["value_y_offset"] = value_y_offset
        if sig_y_offset is not None:
            self._annotation_settings["sig_y_offset"] = sig_y_offset
        if sig_offset is not None:
            # Backward-compatible alias: old symmetric offset behavior.
            self._annotation_settings["value_y_offset"] = sig_offset
            self._annotation_settings["sig_y_offset"] = -sig_offset
        return self

    def set_axes(
        self,
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        tick_rotation: Optional[float] = None,
        axis_labelsize: Optional[int] = None,
        tick_labelsize: Optional[int] = None,
        title_size: Optional[int] = None,
        yaxis_side: Optional[str] = None,
        spine_visible: Optional[bool] = None,
    ) -> "HeatmapPlot":
        if title is not None:
            self._axes_settings["title"] = title
        if xlabel is not None:
            self._axes_settings["xlabel"] = xlabel
        if ylabel is not None:
            self._axes_settings["ylabel"] = ylabel
        if tick_rotation is not None:
            self._axes_settings["tick_rotation"] = tick_rotation
        if axis_labelsize is not None:
            self._axes_settings["axis_labelsize"] = axis_labelsize
        if tick_labelsize is not None:
            self._axes_settings["tick_labelsize"] = tick_labelsize
        if title_size is not None:
            self._axes_settings["title_size"] = title_size
        if yaxis_side is not None:
            self._axes_settings["yaxis_side"] = yaxis_side
        if spine_visible is not None:
            self._axes_settings["spine_visible"] = spine_visible
        return self

    def set_colorbar(
        self,
        show: Optional[bool] = None,
        label: Optional[str] = None,
        ticks: Optional[Sequence[float]] = None,
        fraction: Optional[float] = None,
        pad: Optional[float] = None,
        aspect: Optional[float] = None,
    ) -> "HeatmapPlot":
        if show is not None:
            self._colorbar_settings["show"] = show
        if label is not None:
            self._colorbar_settings["label"] = label
        if ticks is not None:
            self._colorbar_settings["ticks"] = list(ticks)
        if fraction is not None:
            self._colorbar_settings["fraction"] = fraction
        if pad is not None:
            self._colorbar_settings["pad"] = pad
        if aspect is not None:
            self._colorbar_settings["aspect"] = aspect
        return self

    def _display_row_index(self, row: int) -> int:
        if self.origin == "upper":
            return self.n_rows - 1 - row
        return row

    def _format_value(self, value: float) -> str:
        return format(value, self._annotation_settings["fmt"])

    def _format_sig(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (bool, np.bool_)):
            return "*" if value else ""
        if value == 0:
            return ""
        return str(value)

    def _stars_from_pvalue(self, value: float) -> str:
        if value is None or np.isnan(value):
            return ""
        if value <= 0.001:
            return "***"
        if value <= 0.01:
            return "**"
        if value <= 0.05:
            return "*"
        return ""

    def _cell_patch(self, x: int, y: int, color: Any):
        width = self._cell_settings["width"]
        height = self._cell_settings["height"]
        left = x - width / 2
        bottom = y - height / 2

        if self._cell_settings["shape"] == "rect":
            return Rectangle(
                (left, bottom),
                width,
                height,
                linewidth=self._cell_settings["linewidth"],
                edgecolor=self._cell_settings["edgecolor"],
                facecolor=color,
                alpha=self._cell_settings["alpha"],
            )

        return FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle=f"round,pad=0.0,rounding_size={self._cell_settings['rounding_size']}",
            linewidth=self._cell_settings["linewidth"],
            edgecolor=self._cell_settings["edgecolor"],
            facecolor=color,
            alpha=self._cell_settings["alpha"],
        )

    def plot(self, return_ax: bool = False):
        self._create_figure()

        cmap = self._matrix_settings["cmap"]
        vmin = self._matrix_settings["vmin"]
        vmax = self._matrix_settings["vmax"]
        norm = Normalize(vmin=vmin, vmax=vmax)

        self.ax.set_xlim(-0.5, self.n_cols - 0.5)
        self.ax.set_ylim(-0.5, self.n_rows - 0.5)

        for row in range(self.n_rows):
            display_row = self._display_row_index(row)
            for col in range(self.n_cols):
                value = self.data[row, col]
                patch = self._cell_patch(col, display_row, cmap(norm(value)))
                self.ax.add_patch(patch)

                if self._annotation_settings["show"]:
                    sig_text = ""
                    if self._annotation_settings["show_sig"]:
                        if self.sig_matrix is not None:
                            sig_text = self._format_sig(self.sig_matrix[row, col])
                        elif self.pvalue_matrix is not None:
                            sig_text = self._stars_from_pvalue(self.pvalue_matrix[row, col])

                    if sig_text:
                        self.ax.text(
                            col,
                            display_row + self._annotation_settings["value_y_offset"],
                            self._format_value(value),
                            ha="center",
                            va="center",
                            fontsize=self._annotation_settings["fontsize"],
                            color=self._annotation_settings["color"],
                        )
                        self.ax.text(
                            col,
                            display_row + self._annotation_settings["sig_y_offset"],
                            sig_text,
                            ha="center",
                            va="center",
                            fontsize=self._annotation_settings["sig_fontsize"],
                            color=self._annotation_settings["color"],
                        )
                    else:
                        self.ax.text(
                            col,
                            display_row,
                            self._format_value(value),
                            ha="center",
                            va="center",
                            fontsize=self._annotation_settings["fontsize"],
                            color=self._annotation_settings["color"],
                        )

        self.ax.set_xticks(np.arange(self.n_cols))
        self.ax.set_yticks(np.arange(self.n_rows))
        self.ax.set_xticklabels(self.x_labels, rotation=self._axes_settings["tick_rotation"], ha="right")

        y_labels = self.y_labels[::-1] if self.origin == "upper" else self.y_labels
        self.ax.set_yticklabels(y_labels)

        if self._axes_settings["yaxis_side"] == "right":
            self.ax.yaxis.tick_right()
            self.ax.yaxis.set_label_position("right")
        else:
            self.ax.yaxis.tick_left()
            self.ax.yaxis.set_label_position("left")

        self.ax.set_xlabel(
            self._axes_settings["xlabel"], fontsize=self._axes_settings["axis_labelsize"]
        )
        self.ax.set_ylabel(
            self._axes_settings["ylabel"], fontsize=self._axes_settings["axis_labelsize"]
        )
        if self._axes_settings["title"] is not None:
            self.ax.set_title(
                self._axes_settings["title"], fontsize=self._axes_settings["title_size"], pad=20
            )

        for spine in self.ax.spines.values():
            spine.set_visible(self._axes_settings["spine_visible"])
        self.ax.tick_params(axis="both", which="both", length=0)
        self.ax.tick_params(axis="x", labelsize=self._axes_settings["tick_labelsize"])
        self.ax.tick_params(axis="y", labelsize=self._axes_settings["tick_labelsize"])

        if self._colorbar_settings["show"]:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = self.fig.colorbar(
                sm,
                ax=self.ax,
                fraction=self._colorbar_settings["fraction"],
                pad=self._colorbar_settings["pad"],
                aspect=self._colorbar_settings["aspect"],
            )
            cbar.outline.set_visible(False)
            if self._colorbar_settings["ticks"] is not None:
                cbar.set_ticks(self._colorbar_settings["ticks"])
            if self._colorbar_settings["label"]:
                cbar.set_label(self._colorbar_settings["label"], rotation=270, labelpad=15)
            cbar.ax.tick_params(length=4, color="#999999")

        self._apply_tight_layout()
        return self.ax if return_ax else self.fig
