"""Localize the text margins of saved Matplotlib reports for display."""

from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from src.dashboard_labels import SENTIMENT_LABELS, training_label


_FONT_PATH = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


def _plot_bounds(image):
    # The generated reports have a dark rectangular frame around the data area.
    dark = (np.asarray(image) < 96).all(axis=2)
    horizontal = np.flatnonzero(dark.sum(axis=1) > image.width * 0.65)
    if not horizontal.size:
        return None
    top, bottom = int(horizontal[0]), int(horizontal[-1])
    if bottom - top < image.height / 2:
        return None
    vertical = np.flatnonzero(dark[top:bottom + 1].mean(axis=0) > 0.95)
    if len(vertical) < 2:
        return None
    return int(vertical[0]), top, int(vertical[-1]), bottom


def _replace_text(image, region, label, font, *, align="center", vertical=False, source=None):
    left, top, right, bottom = region
    if left >= right or top >= bottom:
        return
    background = image.getpixel((0, 0))
    original = image.crop(region)
    ink = ImageChops.difference(original, Image.new("RGB", original.size, background)).getbbox()
    if ink is None:
        return
    # A metrics file from another report may describe different legend entries.
    if source is not None and abs(ink[2] - ink[0] - font.getlength(source)) > font.size:
        return

    font_left, font_top, font_right, font_bottom = font.getbbox(label)
    mask = Image.new("L", (font_right - font_left, font_bottom - font_top))
    ImageDraw.Draw(mask).text((-font_left, -font_top), label, font=font, fill=255)
    mask = mask.crop(mask.getbbox())
    if vertical:
        mask = mask.transpose(Image.Transpose.ROTATE_90)

    old_left, old_top, old_right, old_bottom = ink
    if align == "left":
        x = old_left
    elif align == "right":
        x = old_right - mask.width
    else:
        x = (old_left + old_right - mask.width) // 2
    y = (old_top + old_bottom - mask.height) // 2
    if x < 0 or y < 0 or x + mask.width > original.width or y + mask.height > original.height:
        return
    image.paste(background, (left + old_left, top + old_top, left + old_right, top + old_bottom))
    image.paste((0, 0, 0), (left + x, top + y, left + x + mask.width, top + y + mask.height), mask)


def _localize_legend(image, top, font, configurations):
    labels = [(value, training_label(value)) for value in sorted(set(configurations))]
    if all(source == label for source, label in labels):
        return
    # The comparison legend places a colored swatch to the left of each label.
    pixels = np.asarray(image)[top:]
    swatches = (np.ptp(pixels, axis=2) > 60).any(axis=0)
    edges = np.flatnonzero(np.diff(swatches, prepend=False, append=False))
    if len(edges) != 2 * len(labels):
        return
    for (source, label), start, end in zip(labels, edges[1::2], [*edges[2::2], image.width]):
        if source != label:
            _replace_text(image, (start, top, end, image.height), label, font, align="left", source=source)


def localize_report_image(filename: str, image: bytes, *, configurations=()) -> bytes:
    """Return Turkish display bytes for the two reports rendered by src.train."""
    if filename not in {"confusion_matrix.png", "model_comparison.png"}:
        return image

    with Image.open(BytesIO(image)) as original:
        dpi = original.info.get("dpi", (160, 160))
        localized = original.convert("RGB")
    bounds = _plot_bounds(localized)
    if bounds is None:
        return image

    left, top, right, bottom = bounds
    scale = dpi[0] / 72
    title_font = ImageFont.truetype(_FONT_PATH, round(12 * scale))
    label_font = ImageFont.truetype(_FONT_PATH, round(10 * scale))
    axis_title_margin = round(18 * scale)
    tick_padding = round(5 * scale)

    if filename == "confusion_matrix.png":
        _replace_text(localized, (left, 0, right, top), "Test karışıklık matrisi", title_font)
        _replace_text(localized, (0, top, axis_title_margin, bottom), "Gerçek etiket", label_font, vertical=True)
        x_label_top = bottom + round(20 * scale)
        _replace_text(localized, (left, x_label_top, right, localized.height), "Tahmin edilen etiket", label_font)
        x_edges = np.linspace(left, right, 4, dtype=int)
        y_edges = np.linspace(top, bottom, 4, dtype=int)
        for index, key in enumerate(("negative", "neutral", "positive")):
            label = SENTIMENT_LABELS[key]
            _replace_text(localized, (x_edges[index], bottom + tick_padding, x_edges[index + 1], x_label_top),
                          label, label_font)
            _replace_text(localized, (axis_title_margin, y_edges[index], left - tick_padding, y_edges[index + 1]),
                          label, label_font, align="right")
    else:
        # Labels on bars near the top can overlap the title margin in the original PNG.
        top_of_bars = np.asarray(localized)[top + 1:top + round(17 * scale), left + 1:right]
        if not (np.ptp(top_of_bars, axis=2) > 60).any():
            _replace_text(localized, (left, 0, right, top), "Doğrulamada model karşılaştırması", title_font)
        _replace_text(localized, (0, top, axis_title_margin, bottom), "Makro F1", label_font, vertical=True)
        _localize_legend(localized, bottom + round(24 * scale), label_font, configurations)

    output = BytesIO()
    localized.save(output, format="PNG", dpi=dpi)
    return output.getvalue()
