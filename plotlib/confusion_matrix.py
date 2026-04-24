import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple, Union

from .base import BasePlot


class ConfusionMatrixPlot(BasePlot):
    """
    Publication-quality confusion matrix plot.

    Examples
    --------
    >>> matrix = np.array([[42, 3, 1], [4, 35, 6], [0, 5, 48]])
    >>> plot = (ConfusionMatrixPlot(matrix, labels=["A", "B", "C"])
    ...         .set_normalization("true")
    ...         .set_axes(title="Confusion Matrix")
    ...         .set_colorbar(label="Row-normalized value"))
    >>> plot.show()
    """

    def __init__(
        self,
        matrix: Union[np.ndarray, List[List[float]]],
        labels: Optional[List[str]] = None,
        figsize: Tuple[float, float] = (6, 5),
        dpi: int = 300,
        ax: Optional[plt.Axes] = None,
    ):
        super().__init__(figsize=figsize, dpi=dpi, ax=ax)

        self.matrix = np.asarray(matrix, dtype=float)
        if self.matrix.ndim != 2:
            raise ValueError(f"matrix must be 2D, got shape {self.matrix.shape}")
        if self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError(
                f"matrix must be square, got shape {self.matrix.shape}"
            )

        self.n_classes = self.matrix.shape[0]

        if labels is None:
            self.labels = [str(i) for i in range(self.n_classes)]
        else:
            if len(labels) != self.n_classes:
                raise ValueError(
                    f"labels length {len(labels)} != matrix size {self.n_classes}"
                )
            self.labels = list(labels)

        self._matrix_settings = {
            "cmap": "Blues",
            "vmin": None,
            "vmax": None,
            "normalize": None,
        }

        self._annotation_settings = {
            "show": True,
            "show_counts": True,
            "show_percentages": True,
            "fmt": ".1f",
            "fontsize": 11,
            "fontweight": "normal",
            "threshold": None,
        }

        self._colorbar_settings = {
            "show": True,
            "label": None,
            "shrink": 0.9,
            "pad": None,
        }

        self._axes_settings = {
            "xlabel": "Predicted",
            "ylabel": "True",
            "title": None,
            "tick_rotation": 45,
            "axis_labelsize": 13,
            "tick_labelsize": 11,
            "title_size": 16,
            "spine_linewidth": 1.0,
            "edge_color": "#d7deea",
        }

        self._cell_settings = {
            "linecolor": "white",
            "linewidth": 1.0,
            "diagonal_fontweight": None,
        }

    def set_labels(self, labels: List[str]) -> "ConfusionMatrixPlot":
        if len(labels) != self.n_classes:
            raise ValueError(
                f"labels length {len(labels)} != matrix size {self.n_classes}"
            )
        self.labels = list(labels)
        return self

    def set_normalization(self, mode: Optional[str] = None) -> "ConfusionMatrixPlot":
        valid_modes = {None, "true", "pred", "all"}
        if mode not in valid_modes:
            raise ValueError(
                f"normalize must be one of {sorted(m for m in valid_modes if m is not None)} or None"
            )
        self._matrix_settings["normalize"] = mode
        return self

    def set_annotations(
        self,
        show: Optional[bool] = None,
        show_counts: Optional[bool] = None,
        show_percentages: Optional[bool] = None,
        fmt: Optional[str] = None,
        threshold: Optional[float] = None,
        fontsize: Optional[float] = None,
        fontweight: Optional[str] = None,
    ) -> "ConfusionMatrixPlot":
        if show is not None:
            self._annotation_settings["show"] = show
        if show_counts is not None:
            self._annotation_settings["show_counts"] = show_counts
        if show_percentages is not None:
            self._annotation_settings["show_percentages"] = show_percentages
        if fmt is not None:
            self._annotation_settings["fmt"] = fmt
        if threshold is not None:
            self._annotation_settings["threshold"] = threshold
        if fontsize is not None:
            self._annotation_settings["fontsize"] = fontsize
        if fontweight is not None:
            self._annotation_settings["fontweight"] = fontweight
        return self

    def set_colormap(
        self,
        cmap: str,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> "ConfusionMatrixPlot":
        self._matrix_settings["cmap"] = cmap
        if vmin is not None:
            self._matrix_settings["vmin"] = vmin
        if vmax is not None:
            self._matrix_settings["vmax"] = vmax
        return self

    def set_colorbar(
        self,
        show: Optional[bool] = None,
        label: Optional[str] = None,
        shrink: Optional[float] = None,
        pad: Optional[float] = None,
    ) -> "ConfusionMatrixPlot":
        if show is not None:
            self._colorbar_settings["show"] = show
        if label is not None:
            self._colorbar_settings["label"] = label
        if shrink is not None:
            self._colorbar_settings["shrink"] = shrink
        if pad is not None:
            self._colorbar_settings["pad"] = pad
        return self

    def set_axes(
        self,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        tick_rotation: Optional[float] = None,
        axis_labelsize: Optional[int] = None,
        tick_labelsize: Optional[int] = None,
        title_size: Optional[int] = None,
        spine_linewidth: Optional[float] = None,
        edge_color: Optional[str] = None,
    ) -> "ConfusionMatrixPlot":
        if xlabel is not None:
            self._axes_settings["xlabel"] = xlabel
        if ylabel is not None:
            self._axes_settings["ylabel"] = ylabel
        if title is not None:
            self._axes_settings["title"] = title
        if tick_rotation is not None:
            self._axes_settings["tick_rotation"] = tick_rotation
        if axis_labelsize is not None:
            self._axes_settings["axis_labelsize"] = axis_labelsize
        if tick_labelsize is not None:
            self._axes_settings["tick_labelsize"] = tick_labelsize
        if title_size is not None:
            self._axes_settings["title_size"] = title_size
        if spine_linewidth is not None:
            self._axes_settings["spine_linewidth"] = spine_linewidth
        if edge_color is not None:
            self._axes_settings["edge_color"] = edge_color
        return self

    def set_cell_style(
        self,
        linecolor: Optional[str] = None,
        linewidth: Optional[float] = None,
        diagonal_fontweight: Optional[str] = None,
    ) -> "ConfusionMatrixPlot":
        if linecolor is not None:
            self._cell_settings["linecolor"] = linecolor
        if linewidth is not None:
            self._cell_settings["linewidth"] = linewidth
        if diagonal_fontweight is not None:
            self._cell_settings["diagonal_fontweight"] = diagonal_fontweight
        return self

    def _normalized_matrix(self) -> np.ndarray:
        mode = self._matrix_settings["normalize"]
        matrix = self.matrix.astype(float)

        if mode is None:
            return matrix
        if mode == "true":
            totals = matrix.sum(axis=1, keepdims=True)
        elif mode == "pred":
            totals = matrix.sum(axis=0, keepdims=True)
        else:
            total = matrix.sum()
            if total == 0:
                return np.zeros_like(matrix, dtype=float)
            return matrix / total

        normalized = np.zeros_like(matrix, dtype=float)
        np.divide(matrix, totals, out=normalized, where=totals != 0)
        return normalized

    def _annotation_percentage_matrix(self, normalized_matrix: np.ndarray) -> np.ndarray:
        if self._matrix_settings["normalize"] is None:
            total = self.matrix.sum()
            if total == 0:
                return np.zeros_like(self.matrix, dtype=float)
            return self.matrix / total
        return normalized_matrix

    def _format_annotation(self, count: float, percentage: float) -> str:
        show_counts = self._annotation_settings["show_counts"]
        show_percentages = self._annotation_settings["show_percentages"]
        fmt = self._annotation_settings["fmt"]

        if show_counts and show_percentages and count == 0 and percentage == 0:
            return "0"

        count_text = None
        if show_counts:
            if float(count).is_integer():
                count_text = f"{int(count)}"
            else:
                count_text = f"{count:g}"

        percentage_text = None
        if show_percentages:
            percentage_text = format(percentage * 100, fmt) + "%"

        if count_text and percentage_text:
            return f"{count_text}\n{percentage_text}"
        if count_text:
            return count_text
        if percentage_text:
            return percentage_text
        return ""

    def _annotation_color(self, value: float, vmax: float) -> str:
        threshold = self._annotation_settings["threshold"]
        if threshold is None:
            threshold = vmax / 2 if vmax != 0 else 0
        return "white" if value > threshold else "#23313f"

    def _draw_annotations(
        self,
        display_matrix: np.ndarray,
        percentage_matrix: np.ndarray,
        vmax: float,
    ):
        if not self._annotation_settings["show"]:
            return

        for i in range(self.n_classes):
            for j in range(self.n_classes):
                text = self._format_annotation(self.matrix[i, j], percentage_matrix[i, j])
                if not text:
                    continue

                fontweight = self._annotation_settings["fontweight"]
                if (
                    i == j
                    and self._cell_settings["diagonal_fontweight"] is not None
                ):
                    fontweight = self._cell_settings["diagonal_fontweight"]

                self.ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=self._annotation_settings["fontsize"],
                    fontweight=fontweight,
                    color=self._annotation_color(display_matrix[i, j], vmax),
                )

    def _configure_axes(self):
        self.ax.set_xticks(np.arange(self.n_classes))
        self.ax.set_yticks(np.arange(self.n_classes))
        self.ax.set_xticklabels(self.labels)
        self.ax.set_yticklabels(self.labels)

        self.ax.set_xlabel(
            self._axes_settings["xlabel"],
            fontsize=self._axes_settings["axis_labelsize"],
        )
        self.ax.set_ylabel(
            self._axes_settings["ylabel"],
            fontsize=self._axes_settings["axis_labelsize"],
        )

        if self._axes_settings["title"] is not None:
            self.ax.set_title(
                self._axes_settings["title"],
                fontsize=self._axes_settings["title_size"],
                pad=12,
            )

        self.ax.tick_params(
            axis="both",
            labelsize=self._axes_settings["tick_labelsize"],
            length=0,
        )
        plt.setp(
            self.ax.get_xticklabels(),
            rotation=self._axes_settings["tick_rotation"],
            ha="right",
            rotation_mode="anchor",
        )

        for spine in self.ax.spines.values():
            spine.set_linewidth(self._axes_settings["spine_linewidth"])
            spine.set_color(self._axes_settings["edge_color"])

    def _draw_cell_grid(self):
        self.ax.set_xticks(np.arange(-0.5, self.n_classes, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.n_classes, 1), minor=True)
        self.ax.grid(
            which="minor",
            color=self._cell_settings["linecolor"],
            linestyle="-",
            linewidth=self._cell_settings["linewidth"],
        )
        self.ax.tick_params(which="minor", bottom=False, left=False)

    def plot(self, return_ax: bool = False):
        self._create_figure()

        display_matrix = self._normalized_matrix()
        percentage_matrix = self._annotation_percentage_matrix(display_matrix)

        vmin = self._matrix_settings["vmin"]
        vmax = self._matrix_settings["vmax"]
        if vmin is None:
            vmin = float(np.min(display_matrix))
        if vmax is None:
            vmax = float(np.max(display_matrix))

        if vmax == vmin:
            vmax = vmin + 1e-9

        image = self.ax.imshow(
            display_matrix,
            cmap=self._matrix_settings["cmap"],
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
            interpolation="nearest",
        )

        self._draw_cell_grid()
        self._draw_annotations(display_matrix, percentage_matrix, vmax)
        self._configure_axes()

        if self._colorbar_settings["show"]:
            colorbar_kwargs = {"shrink": self._colorbar_settings["shrink"]}
            if self._colorbar_settings["pad"] is not None:
                colorbar_kwargs["pad"] = self._colorbar_settings["pad"]

            cbar = self.fig.colorbar(image, ax=self.ax, **colorbar_kwargs)
            if self._colorbar_settings["label"] is not None:
                cbar.set_label(
                    self._colorbar_settings["label"],
                    fontsize=self._axes_settings["axis_labelsize"],
                )
            cbar.ax.tick_params(labelsize=self._axes_settings["tick_labelsize"])
            cbar.outline.set_linewidth(self._axes_settings["spine_linewidth"])
            cbar.outline.set_edgecolor(self._axes_settings["edge_color"])

        self._apply_tight_layout()

        if return_ax:
            return self.ax
