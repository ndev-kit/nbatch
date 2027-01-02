"""Tests for matching images and saving results."""

import json

import pytest

from nbatch import find_matching_image, image_stem, replacing, result_path


def make_store(path, content='old', **attributes):
    path.mkdir(parents=True)
    attributes = attributes or {'ome': {'multiscales': []}}
    (path / 'zarr.json').write_text(json.dumps({'attributes': attributes}))
    (path / content).touch()
    return path


@pytest.mark.parametrize(
    ('name', 'stem'),
    [
        ('cells.czi', 'cells'),
        ('cells.ome.tiff', 'cells'),
        ('cells.OME.zarr', 'cells'),
        ('a.b.tif', 'a.b'),
    ],
)
def test_image_stem(name, stem):
    assert image_stem(name) == stem


class TestFindMatchingImage:
    def test_exact_name_comes_first(self, tmp_path):
        for name in ('cells.tif', 'cells.png'):
            (tmp_path / name).touch()
        assert find_matching_image('x/cells.tif', tmp_path).name == 'cells.tif'

    def test_other_extension(self, tmp_path):
        for name in ('cells.tiff', 'cells2.tiff', 'cells.txt'):
            (tmp_path / name).touch()
        match = find_matching_image('x/cells.czi', tmp_path)
        assert match == tmp_path / 'cells.tiff'

    def test_zarr(self, tmp_path):
        store = make_store(tmp_path / 'cells.ome.zarr')
        assert find_matching_image('x/cells.czi', tmp_path) == store

    def test_none(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='cells.czi'):
            find_matching_image('x/cells.czi', tmp_path)

    def test_several(self, tmp_path):
        for name in ('cells.tif', 'cells.png'):
            (tmp_path / name).touch()
        with pytest.raises(ValueError, match='cells.png, cells.tif'):
            find_matching_image('x/cells.czi', tmp_path)


class TestResultPath:
    @pytest.mark.parametrize(
        ('image', 'zarr', 'expected'),
        [
            ('cells.czi', False, 'cells.tiff'),
            ('cells.czi', True, 'cells.ome.zarr'),
            ('cells.ome.tif', True, 'cells.ome.zarr'),
            ('cells.zarr', True, 'cells.zarr'),
            ('cells.ome.zarr', False, 'cells.ome.tiff'),
        ],
    )
    def test_name(self, tmp_path, image, zarr, expected):
        path = result_path(f'x/{image}', tmp_path, zarr=zarr)
        assert path == tmp_path / expected

    def test_never_the_image(self, tmp_path):
        store = make_store(tmp_path / 'cells.ome.zarr')
        with pytest.raises(FileExistsError, match='another folder'):
            result_path(store, tmp_path, zarr=True)
        # a result in the other format can go next to the image
        assert result_path(store, tmp_path).name == 'cells.ome.tiff'

    def test_result_in_the_other_format(self, tmp_path):
        (tmp_path / 'cells.tiff').touch()
        assert result_path('x/cells.czi', tmp_path).name == 'cells.tiff'
        with pytest.raises(FileExistsError, match='already has cells.tiff'):
            result_path('x/cells.czi', tmp_path, zarr=True)


class TestReplacing:
    def test_file(self, tmp_path):
        path = tmp_path / 'cells.tiff'
        for text in ('first', 'second'):
            with replacing(path) as new:
                new.write_text(text)
            assert path.read_text() == text
        assert list(tmp_path.iterdir()) == [path]

    def test_store_is_replaced_as_a_whole(self, tmp_path):
        path = make_store(tmp_path / 'cells.ome.zarr')
        with replacing(path) as new:
            make_store(new, content='new')
        assert {p.name for p in path.iterdir()} == {'zarr.json', 'new'}
        assert list(tmp_path.iterdir()) == [path]

    def test_failure_keeps_the_earlier_result(self, tmp_path):
        path = tmp_path / 'cells.tiff'
        path.write_text('first')
        with pytest.raises(RuntimeError), replacing(path) as new:
            new.write_text('half')
            raise RuntimeError
        assert path.read_text() == 'first'
        assert list(tmp_path.iterdir()) == [path]

    def test_nothing_written_keeps_the_earlier_result(self, tmp_path):
        path = tmp_path / 'cells.tiff'
        path.write_text('first')
        with pytest.raises(FileNotFoundError), replacing(path):
            pass
        assert path.read_text() == 'first'

    @pytest.mark.parametrize('attributes', [{'ome': {'plate': {}}}, {'a': 1}])
    def test_other_folders_are_refused(self, tmp_path, attributes):
        path = make_store(tmp_path / 'plate.zarr', **attributes)
        with pytest.raises(FileExistsError), replacing(path):
            pass
        assert (path / 'old').exists()
