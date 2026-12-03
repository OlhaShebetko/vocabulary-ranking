"""Public errors raised by image ingestion."""


class ImageInputError(Exception):
    """Base error for image input failures."""


class ImageFileNotFoundError(ImageInputError, FileNotFoundError):
    """The requested file does not exist."""


class UnsupportedImageExtensionError(ImageInputError, ValueError):
    """The filename extension is not supported."""


class CorruptedImageError(ImageInputError, ValueError):
    """The file cannot be identified, verified, or fully decoded."""


class InvalidImageError(ImageInputError, ValueError):
    """The input is not a valid static image for this pipeline."""
