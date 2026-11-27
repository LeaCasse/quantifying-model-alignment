from __future__ import annotations

from pathlib import Path

from matplotlib.image import imread

from .style import apply_style, plt, save_figure


def plot_registerization_overview() -> Path:
    """Render the current publication overview from its canonical source asset."""
    apply_style()
    asset = Path(__file__).with_name("assets") / "registerization_overview.png"
    image = imread(asset)
    height, width = image.shape[:2]
    figure, axis = plt.subplots(figsize=(12.2, 12.2 * height / width))
    axis.imshow(image)
    axis.set_axis_off()
    figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    output = save_figure(figure, "registerization_overview")
    plt.close(figure)
    return output
