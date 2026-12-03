"""Load static images without imposing a model-specific resize or tensor format."""
from os import PathLike
from pathlib import Path
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import (
    CorruptedImageError,
    ImageFileNotFoundError,
    InvalidImageError,
    UnsupportedImageExtensionError,
)
from .image import ImageData

SUPPORTED_EXTENSIONS = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP",
}


def load_image(path: str | PathLike[str]) -> ImageData:
    """Verify, decode, orient, and convert a file to full-resolution RGB.

    Extensions are case-insensitive and must agree with the decoded format.
    Animated inputs are rejected rather than silently selecting a frame.
    Transparency is dropped by Pillow's RGB conversion (no compositing).
    """
    if not isinstance(path, (str, PathLike)):
        raise InvalidImageError("Expected a filesystem path")
    try:
        source = Path(path)
    except (TypeError, ValueError) as exc:
        raise InvalidImageError("Expected a valid filesystem path") from exc
    if not source.exists():
        raise ImageFileNotFoundError(f"Image file does not exist: {source}")
    if not source.is_file():
        raise InvalidImageError(f"Image path is not a regular file: {source}")
    expected = SUPPORTED_EXTENSIONS.get(source.suffix.lower())
    if expected is None:
        raise UnsupportedImageExtensionError(f"Unsupported image extension: {source.suffix}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as opened:
                if opened.format != expected:
                    raise InvalidImageError(f"Image content does not match its extension: path={source.resolve()} extension={source.suffix} actual_format={opened.format} expected_format={expected}")
                if getattr(opened, "n_frames", 1) != 1:
                    raise InvalidImageError("Only static images are supported")
                opened.verify()
            # verify() invalidates the decoder; reopen and fully load the pixels.
            with Image.open(source) as opened:
                opened.load()
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
                rgb.load()
    except FileNotFoundError as exc:
        raise ImageFileNotFoundError(f"Image file does not exist: {source}") from exc
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImageError("Image exceeds Pillow's pixel limit") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        if isinstance(exc, InvalidImageError):
            raise
        raise CorruptedImageError(f"Cannot decode image: {source}") from exc
    return ImageData(rgb=rgb, source_path=source, source_format=expected)


class PillowImagePreprocessor:
    """Adapter satisfying the existing ImagePreprocessor protocol."""

    def preprocess(self, image: object) -> ImageData:
        if not isinstance(image, (str, PathLike)):
            raise InvalidImageError("PillowImagePreprocessor expects a filesystem path")
        return load_image(image)
