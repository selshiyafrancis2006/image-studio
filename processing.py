
"""Image processing functions for Smart Image Enhancement Studio."""

import io
import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 25_000_000


def load_image(data: bytes):
    """Decode image bytes into RGB and optional alpha channel."""
    try:
        img = Image.open(io.BytesIO(data))

        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Image is too large (limit: 25 megapixels).")

        img = ImageOps.exif_transpose(img)

        if img.mode.startswith("I;16"):
            img = Image.fromarray((np.array(img) >> 8).astype(np.uint8))

        alpha = None

        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            img = img.convert("RGBA")
            alpha = np.array(img.getchannel("A"))

        rgb = np.array(img.convert("RGB"))

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read this image.") from exc

    return rgb, alpha


def adjust(rgb, brightness=0, contrast=1.0):
    """Adjust image brightness and contrast."""
    out = (rgb.astype(np.float32) - 128) * contrast + 128 + brightness
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def equalize(rgb, method="None", clip_limit=2.0):
    """Apply histogram equalization."""
    if method == "None":
        return rgb.copy()

    y, cr, cb = cv2.split(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    )

    if method == "Global":
        y = cv2.equalizeHist(y)

    elif method == "CLAHE":
        y = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(8, 8)
        ).apply(y)

    else:
        raise ValueError(f"Unknown method: {method}")

    return cv2.cvtColor(
        cv2.merge((y, cr, cb)),
        cv2.COLOR_YCrCb2RGB
    )


def enhance(rgb, brightness=0, contrast=1.0,
            method="None", clip_limit=2.0):
    return adjust(
        equalize(rgb, method, clip_limit),
        brightness,
        contrast
    )


def compare(before, after, position=50):
    """Create a before-and-after split comparison."""
    width = before.shape[1]
    x = int(round(width * position / 100))

    out = after.copy()
    out[:, :x] = before[:, :x]

    if 0 < x < width:
        line = max(1, width // 400)
        out[:, max(0, x-line):x+line] = 255

    return out


def histogram(rgb):
    """Calculate RGB and luminance histograms."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    planes = {
        "Red": rgb[..., 0],
        "Green": rgb[..., 1],
        "Blue": rgb[..., 2],
        "Luminance": gray
    }

    return {
        key: np.bincount(value.ravel(), minlength=256)
        for key, value in planes.items()
    }


def stats(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(gray.mean()), float(gray.std())


def encode(rgb, alpha=None, fmt="PNG", quality=95):
    img = Image.fromarray(rgb)

    if alpha is not None:
        img.putalpha(Image.fromarray(alpha))

        if fmt == "JPEG":
            flat = Image.new("RGB", img.size, "white")
            flat.paste(img, mask=img.getchannel("A"))
            img = flat

    buf = io.BytesIO()

    img.save(
        buf,
        format=fmt,
        **({"quality": quality} if fmt == "JPEG" else {})
    )

    return buf.getvalue()
