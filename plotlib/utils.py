import os
import matplotlib.pyplot as plt
from matplotlib import font_manager


def set_publication_style(
    arial_path: str = "/usr/share/fonts/truetype/Arial/Arial.ttf",
):
    """
    Set publication-quality matplotlib style.

    This function configures:
    1. Arial font family (publication standard)
    2. PDF font embedding (Type 42 - editable, not outlined)
    3. Seaborn paper theme (clean academic style)

    Parameters
    ----------
    arial_path : str
        Path to Arial font file if not installed system-wide

    Notes
    -----
    This is a global configuration that affects all matplotlib plots.
    Call once at the beginning of your script/notebook.
    Individual plot parameters (font sizes, line widths, etc.) can still
    override these defaults.
    """
    # Auto-load Arial if missing
    arial_found = False
    for f in font_manager.fontManager.ttflist:
        if "arial" in f.name.lower():
            arial_found = True
            break

    if not arial_found:
        if os.path.exists(arial_path):
            font_manager.fontManager.addfont(arial_path)
            print("✓ Arial font loaded from specified path.")
        else:
            print(
                "⚠ Arial font not found. Using system default. "
                "For publication quality, install Arial or provide the correct path."
            )

    # Apply seaborn paper theme
    plt.style.use("seaborn-v0_8-paper")

    # Critical publication settings (font family & PDF embedding)
    plt.rcParams.update(
        {
            # Font family
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            # PDF font embedding (Type 42 = editable text, not outlined curves)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
