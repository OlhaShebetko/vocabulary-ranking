"""Model-independent image representation backed by Pillow."""
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .errors import InvalidImageError


@dataclass(frozen=True)
class ImageData:
    """Full-resolution, orientation-corrected RGB pixels and source metadata.

    Pillow images are mutable. Model adapters should use copy_rgb() before
    modifying pixels, resizing, or applying model-specific preprocessing.
    """

    rgb: Image.Image
    source_path: Path
    source_format: str

    def __post_init__(self) -> None:
        if not isinstance(self.rgb, Image.Image):
            raise InvalidImageError("rgb must be a Pillow image")
        if self.rgb.mode != "RGB" or self.rgb.width <= 0 or self.rgb.height <= 0:
            raise InvalidImageError("ImageData requires nonempty RGB pixels")

    @property
    def width(self) -> int:
        return self.rgb.width

    @property
    def height(self) -> int:
        return self.rgb.height

    def copy_rgb(self) -> Image.Image:
        """Return independent pixels for a model's own preprocessing."""
        return self.rgb.copy()
