from pathlib import Path

from PIL import Image, ImageOps
import pytest

from vocabulary_ranking.vision.errors import (
    CorruptedImageError, ImageFileNotFoundError, InvalidImageError,
    UnsupportedImageExtensionError,
)
from vocabulary_ranking.vision.image import ImageData
from vocabulary_ranking.vision.preprocessing import load_image, PillowImagePreprocessor


@pytest.mark.parametrize("extension, fmt", [("jpg", "JPEG"), ("jpeg", "JPEG"), ("PNG", "PNG"), ("webp", "WEBP")])
def test_supported_formats(tmp_path, extension, fmt):
    path = tmp_path / f"image.{extension}"
    Image.new("RGB", (7, 5), "red").save(path, format=fmt)
    data = load_image(path)
    assert (data.width, data.height) == (7, 5)
    assert data.rgb.mode == "RGB"
    assert data.source_path == path
    assert data.source_format == fmt
    # Pixels remain available after the loader closes the source file.
    assert data.rgb.getpixel((0, 0))[0] > 240


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "LA", "RGB"])
def test_rgb_conversion(tmp_path, mode):
    path = tmp_path / "image.png"
    original = Image.new(mode, (4, 3))
    original.save(path)
    result = load_image(path)
    assert result.rgb.mode == "RGB"
    assert result.rgb.tobytes() == original.convert("RGB").tobytes()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation(tmp_path, orientation):
    path = tmp_path / "oriented.png"
    original = Image.new("RGB", (3, 2))
    original.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255),
                      (255, 255, 0), (0, 255, 255), (255, 0, 255)])
    exif = Image.Exif()
    exif[274] = orientation
    original.save(path, exif=exif)
    transforms = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                  4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                  6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                  8: Image.Transpose.ROTATE_90}
    expected = original if orientation == 1 else original.transpose(transforms[orientation])
    data = load_image(path)
    assert data.rgb.size == expected.size
    assert data.rgb.tobytes() == expected.tobytes()
    # Orientation 1 already denotes upright pixels and Pillow preserves it.
    assert data.rgb.getexif().get(274) == (1 if orientation == 1 else None)
    assert ImageOps.exif_transpose(data.rgb).tobytes() == data.rgb.tobytes()


def test_model_copy_keeps_original(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (9, 5), "red").save(path)
    data = PillowImagePreprocessor().preprocess(str(path))
    model_image = data.copy_rgb()
    model_image.putpixel((0, 0), (0, 0, 0))
    model_image.thumbnail((2, 2))
    assert data.rgb.size == (9, 5)
    assert data.rgb.getpixel((0, 0)) == (255, 0, 0)


def test_missing_file(tmp_path):
    with pytest.raises(ImageFileNotFoundError):
        load_image(tmp_path / "missing.jpg")


@pytest.mark.parametrize("extension", ["gif", "bmp", "tiff", ""])
def test_unsupported_extension(tmp_path, extension):
    path = tmp_path / ("image." + extension)
    Image.new("RGB", (2, 2)).save(path, format="PNG")
    with pytest.raises(UnsupportedImageExtensionError):
        load_image(path)


@pytest.mark.parametrize("content", [b"", b"not an image", b"\x89PNG\r\n\x1a\n"])
def test_corrupted_image(tmp_path, content):
    path = tmp_path / "bad.png"
    path.write_bytes(content)
    with pytest.raises(CorruptedImageError):
        load_image(path)


def test_truncated_pixels(tmp_path):
    path = tmp_path / "truncated.jpg"
    Image.new("RGB", (20, 20)).save(path)
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(CorruptedImageError):
        load_image(path)


def test_format_mismatch(tmp_path):
    path = tmp_path / "wrong.jpg"
    Image.new("RGB", (2, 2)).save(path, format="PNG")
    with pytest.raises(InvalidImageError):
        load_image(path)


def test_animated_image(tmp_path):
    path = tmp_path / "animated.png"
    Image.new("RGB", (2, 2), "red").save(
        path, save_all=True, append_images=[Image.new("RGB", (2, 2), "blue")])
    with pytest.raises(InvalidImageError):
        load_image(path)


@pytest.mark.parametrize("value", [None, 12, object(), b"image.png"])
def test_invalid_input(value):
    with pytest.raises(InvalidImageError):
        PillowImagePreprocessor().preprocess(value)


def test_directory(tmp_path):
    with pytest.raises(InvalidImageError):
        load_image(tmp_path)


@pytest.mark.parametrize("rgb", [None, Image.new("L", (2, 2)), Image.new("RGB", (0, 2))])
def test_invalid_image_data(rgb):
    with pytest.raises(InvalidImageError):
        ImageData(rgb, Path("image.png"), "PNG")


def test_pixel_limit(tmp_path, monkeypatch):
    path = tmp_path / "large.png"
    Image.new("RGB", (5, 5)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 20)
    with pytest.raises(InvalidImageError):
        load_image(path)
