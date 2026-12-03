"""Shared SUN397 category/image sampler for full trees and compact archives."""
import random
from pathlib import PurePosixPath
from .schema import DatasetValidationError

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp'}


def class_names(text):
    names = [line.strip() for line in text.splitlines() if line.strip()]
    if (not names or len(set(names)) != len(names) or
        any(not name.startswith('/') or '..' in PurePosixPath(name).parts or '\\' in name for name in names)):
        raise DatasetValidationError('Malformed/duplicate SUN397 ClassName.txt')
    return names


def validate_selection_settings(categories, per_category, seed):
    for value in (categories, per_category):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise DatasetValidationError('SUN category/image counts must be positive integers')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DatasetValidationError('SUN selection seed must be an integer')


def select_sun_paths(names, files_for_category, *, categories=100, per_category=20, seed=42):
    """Same sorted-input Random.sample sequence as the original full-tree builder.

    Sort categories before sampling, sort chosen categories, sort each file pool,
    sample its images with the same local RNG, then sort selected paths. Callers
    supply pathlib paths so nested-path ordering matches the original builder.
    No replacement of deficient categories and no tuning input are supported.
    """
    validate_selection_settings(categories, per_category, seed)
    if categories > len(names):
        raise DatasetValidationError('Requested SUN category count exceeds ClassName.txt')
    rng = random.Random(seed)
    chosen = sorted(rng.sample(sorted(names), categories))
    selected = []
    for name in chosen:
        files = sorted(files_for_category(name))
        if len(files) < per_category:
            raise DatasetValidationError(f'SUN category {name}: needs {per_category} images, found {len(files)}')
        selected.extend((name, path) for path in sorted(rng.sample(files, per_category)))
    return chosen, selected
