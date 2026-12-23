### LIST OF FUNCTIONS USED TO VISUALIZE THE PREPROCESSING IN process_swiftsketch.py
import cairosvg
from PIL import Image
import io
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from PIL import Image


def svg_to_image(points, color="rgb(0, 0, 0)") -> Image.Image:
    """
    Rasterizes an SVG generated from `points` into a PIL RGB image with white background.
    """
    from vlm_drawing.utils import recompose_sketch
    svg_str = recompose_sketch(points, color=color)
    png_bytes = cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), output_width=500, output_height=500)
    image = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    background = Image.new("RGB", image.size, (255, 255, 255))
    background.paste(image, mask=image.split()[3])
    return background

def make_side_by_side_gif_from_points(points_list, new_points, output_path, duration=100):
    """
    Create a GIF that shows the original sketch on the left, and a growing path on the right.
    
    Args:
        points_list: The original full list of points.
        sorted_pairs: A list of pairs where each pair[0] is a new point to add incrementally.
        output_path: Path to save the final GIF.
        duration: Frame duration in milliseconds.
    """
    original_image = svg_to_image(points_list)
    frames = []

    for i in range(len(new_points)):
        right_image = svg_to_image(new_points[:i])
        combined = Image.new("RGB", (1000, 500), (255, 255, 255))
        combined.paste(original_image, (0, 0))
        combined.paste(right_image, (500, 0))
        frames.append(combined)

    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0
        )

def get_stroke_colors(n_strokes=32, cmap_name="viridis"):
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(1, n_strokes)
    stroke_colors = [
        "rgb({0}, {1}, {2})".format(
            int(r * 255), int(g * 255), int(b * 255)
        )
        for (r, g, b, _) in [cmap(norm(i)) for i in range(1, n_strokes + 1)]
    ]
    return stroke_colors


def save_image_with_legend(image, save_path, n_strokes=32, cmap_name="viridis"):
    # Setup figure and axes
    fig = plt.figure(figsize=(4, 5))  # Adjust size as needed
    gs = fig.add_gridspec(2, 1, height_ratios=[10, 1], hspace=0.05)

    ax_img = fig.add_subplot(gs[0])
    ax_cbar = fig.add_subplot(gs[1])

    # Show image
    ax_img.imshow(image)
    ax_img.axis('off')

    # Add colorbar
    cmap = plt.get_cmap(cmap_name)
    norm = mpl.colors.Normalize(vmin=1, vmax=n_strokes)
    cbar = mpl.colorbar.ColorbarBase(
        ax_cbar,
        cmap=cmap,
        norm=norm,
        orientation='horizontal',
        ticks=[1, n_strokes]
    )
    cbar.ax.set_xticklabels([str(1), str(n_strokes)])  # optional: force integer labels
    cbar.set_label('Stroke Order', fontsize=10)

    # Save to file
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_svg_as_jpeg(svg_content, path="test/test_raster.jpg"):
    # Convert SVG to PNG (RGBA)
    filelike_obj = io.BytesIO(cairosvg.svg2png(bytestring=svg_content.encode("utf-8")))
    raster = Image.open(filelike_obj).convert("RGBA")

    # Composite onto white background
    white_bg = Image.new("RGB", raster.size, (255, 255, 255))
    white_bg.paste(raster, mask=raster.getchannel("A"))

    # Save as JPEG
    white_bg.save(path, format="JPEG", quality=95)