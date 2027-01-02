"""Names for the results of a batch, and replacing earlier results safely."""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from nbatch._discovery import image_stem

if TYPE_CHECKING:
    from collections.abc import Iterator

_TIFF = ('.tif', '.tiff')


def result_path(
    image_file: str | Path, directory: str | Path, *, zarr: bool = False
) -> Path:
    """Where to save the result for an image, as OME-TIFF or OME-Zarr.

    Parameters
    ----------
    image_file : str | Path
        The image that the result is made from.
    directory : str | Path
        The folder for the results.
    zarr : bool, optional
        Save an OME-Zarr instead of an OME-TIFF. Default is False.

    Returns
    -------
    Path
        A path in `directory`. An earlier result can be there already.

    Raises
    ------
    FileExistsError
        If the result would replace the image itself, or if the folder has a
        result for this image in the other format.

    Examples
    --------
    >>> result_path('images/cells.czi', 'results')
    PosixPath('results/cells.tiff')
    >>> result_path('images/cells.czi', 'results', zarr=True)
    PosixPath('results/cells.ome.zarr')
    """
    image_file, directory = Path(image_file), Path(directory)
    is_zarr = image_file.suffix.lower() == '.zarr'
    if zarr:
        name = image_file.name if is_zarr else f'{image_file.stem}.ome.zarr'
        if not is_zarr and image_file.stem.lower().endswith('.ome'):
            name = f'{image_file.stem}.zarr'
    else:
        name = f'{image_file.stem}.tiff'
    path = directory / name

    if _is_same(path, image_file):
        raise FileExistsError(
            'Choose another folder for the results: saving there would '
            f'replace the image {image_file.name}.'
        )
    other_format = _TIFF if zarr else ('.zarr',)
    others = [
        p.name
        for p in (directory.iterdir() if directory.is_dir() else ())
        if p.suffix.lower() in other_format
        and image_stem(p) == image_stem(image_file)
        and not _is_same(p, image_file)
    ]
    if others:
        raise FileExistsError(
            f'{directory} already has {others[0]}. Remove it, or choose '
            f'another folder, before saving {name}.'
        )
    return path


def _is_same(path: Path, other: Path) -> bool:
    return path.exists() and other.exists() and path.samefile(other)


@contextmanager
def replacing(path: str | Path) -> Iterator[Path]:
    """Write a result elsewhere, then move it to *path* once it is complete.

    Replaces an earlier file or Zarr store as a whole. If writing fails, the
    earlier one stays as it was.

    Parameters
    ----------
    path : str | Path
        Where the result goes, in a folder that exists.

    Yields
    ------
    Path
        The path to write to. It has the same name, and doesn't exist yet.

    Raises
    ------
    FileExistsError
        If a folder at *path* is anything but a Zarr store of one image.

    Examples
    --------
    >>> with replacing('results/cells.tiff') as new:
    ...     new.write_bytes(data)
    """
    path = Path(path)
    if path.is_dir() and not _holds_one_image(path):
        raise FileExistsError(
            f'{path} is a folder, but not an OME-Zarr of one image, so it '
            'is not replaced.'
        )
    # next to the result, so that moving it is only a rename
    folder = Path(tempfile.mkdtemp(prefix='.nbatch-', dir=path.parent))
    old = folder / 'old'
    try:
        (folder / 'new').mkdir()
        new = folder / 'new' / path.name
        yield new
        if path.exists():
            path.rename(old)
        try:
            new.rename(path)
        except OSError:
            if old.exists():
                old.rename(path)
            raise
    finally:
        # a result that couldn't be put back is the only copy
        if path.exists() or not old.exists():
            shutil.rmtree(folder, ignore_errors=True)


def _holds_one_image(store: Path) -> bool:
    """Whether the metadata of an OME-Zarr describes one image."""
    for name in ('zarr.json', '.zattrs'):
        try:
            attrs = json.loads((store / name).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        attrs = attrs.get('attributes', attrs)
        return 'multiscales' in attrs.get('ome', attrs)
    return False
