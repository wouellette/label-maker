"""Tests for label.py"""
import unittest
import copy
import os
import tempfile
from unittest.mock import patch

import numpy as np

from PIL import Image
from mercantile import bounds

import label_maker.label as label_module
from label_maker.label import _mapper, _convert_coordinates, _pixel_bbox, _pixel_bounds_convert, _bbox_class

class TestLabel(unittest.TestCase):
    """Tests for private label functions"""
    def test_mapper(self):
        """Test for private function _mapper"""
        # test tile data has one building feature with bbox [100, 100, 300, 300] within the tile
        test_tile_data = b'\x1a5\n\x03osm\x12\x18\x12\x02\x00\x00\x18\x03"\x10\t\xc8\x01\xb8>\x1a\x00\x8f\x03\x90\x03\x00\x00\x90\x03\x0f\x1a\x08building"\x05\n\x03yes(\x80 x\x01'
        classes = [dict(name="Building", filter=['has', 'building'])]
        x, y, z = (1, 2, 3)

        # for classification we return the one-hot array
        ml_type = 'classification'
        tile, label = _mapper(x, y, z, test_tile_data, dict(ml_type=ml_type, classes=classes))
        self.assertEqual(tile, ('{!s}-{!s}-{!s}'.format(x, y, z)))
        self.assertTrue(np.array_equal(label, np.array([0, 169], dtype=np.int)))

        # for object-detection we return the bounding box and class
        ml_type = 'object-detection'
        tile, label = _mapper(x, y, z, test_tile_data, dict(ml_type=ml_type, classes=classes))
        self.assertEqual(tile, ('{!s}-{!s}-{!s}'.format(x, y, z)))
        self.assertTrue(np.array_equal(label, np.array([[2, 232, 23, 253, 1]], dtype=np.int)))

        # for segmentation we return the rasterized image
        ml_type = 'segmentation'
        tile, label = _mapper(x, y, z, test_tile_data, dict(ml_type=ml_type, classes=classes))
        match_label = np.zeros((256, 256), dtype=np.int)
        match_label[236:249, 6:19] = 1
        self.assertEqual(tile, ('{!s}-{!s}-{!s}'.format(x, y, z)))
        self.assertTrue(np.array_equal(label, match_label))

    def test_classification_accumulates_area_without_mutating_features(self):
        ring = [[0, 0], [4096, 0], [4096, 4096], [0, 4096], [0, 0]]
        features = [
            {'properties': {'building': 'yes'}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}},
            {'properties': {'building': 'yes'}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}},
        ]
        decoded = {'osm': {'features': features}}
        original = copy.deepcopy(decoded)
        classes = [dict(name='Building', filter=['has', 'building'])]

        with patch.object(label_module.mapbox_vector_tile, 'decode', return_value=decoded):
            _, label = _mapper(1, 2, 3, b'tile', dict(ml_type='classification', classes=classes))

        self.assertEqual(label.tolist(), [0, 2 * 255 * 255])
        self.assertEqual(decoded, original)

    def test_make_labels_merges_overlapping_country_tiles(self):
        tile = '1-1-2'
        west, south, east, north = bounds(1, 1, 2)
        inset_bbox = [west + (east - west) * .1, south + (north - south) * .1,
                      east - (east - west) * .1, north - (north - south) * .1]

        class_labels = {
            'first': np.array([0, 5, 0]),
            'second': np.array([0, 7, 0]),
        }
        with tempfile.TemporaryDirectory() as destination:
            # Keep the temp directory alive while checking both machine-readable outputs.
            for country in class_labels:
                open(os.path.join(destination, '{}-z2.mbtiles'.format(country)), 'a').close()

            def reduce_class(_config, _mapper, callback, _done):
                country = os.path.basename(_config['source']).split('-z')[0]
                callback((tile, class_labels[country]))

            classes = [dict(name='one', filter=[]), dict(name='two', filter=[])]
            with patch.object(label_module.np, 'int', int, create=True), \
                    patch.object(label_module, 'tilereduce', side_effect=reduce_class):
                label_module.make_labels(destination, 2, list(class_labels), classes,
                                         'classification', inset_bbox, False)
            labels = np.load(os.path.join(destination, 'labels.npz'))
            self.assertEqual(labels[tile].tolist(), [0, 12, 0])
            with open(os.path.join(destination, 'classification.geojson')) as geojson_file:
                feature = __import__('json').load(geojson_file)['features'][0]
            self.assertEqual(feature['properties']['label'], [0, 1, 0])
            self.assertEqual(feature['properties']['label_area'], [0, 12, 0])

        box_labels = {
            'first': np.array([[10, 10, 20, 20, 1]]),
            'second': np.array([[30, 30, 40, 40, 1]]),
        }
        with tempfile.TemporaryDirectory() as destination:
            for country in box_labels:
                open(os.path.join(destination, '{}-z2.mbtiles'.format(country)), 'a').close()

            def reduce_boxes(_config, _mapper, callback, _done):
                country = os.path.basename(_config['source']).split('-z')[0]
                callback((tile, box_labels[country]))

            with patch.object(label_module.np, 'int', int, create=True), \
                    patch.object(label_module, 'tilereduce', side_effect=reduce_boxes):
                label_module.make_labels(destination, 2, list(box_labels), classes,
                                         'object-detection', inset_bbox, False)
            labels = np.load(os.path.join(destination, 'labels.npz'))
            self.assertEqual(labels[tile].shape, (2, 5))
            with Image.open(os.path.join(destination, 'labels', tile + '.png')) as image:
                self.assertEqual(image.getpixel((10, 10)), label_module.class_color(1))
                self.assertEqual(image.getpixel((30, 30)), label_module.class_color(1))

        segment_labels = {}
        for country, row, col, class_index in [('first', 10, 10, 1), ('second', 30, 30, 2)]:
            segment = np.zeros((256, 256), dtype=int)
            segment[row, col] = class_index
            segment_labels[country] = segment
        with tempfile.TemporaryDirectory() as destination:
            for country in segment_labels:
                open(os.path.join(destination, '{}-z2.mbtiles'.format(country)), 'a').close()

            def reduce_segments(_config, _mapper, callback, _done):
                country = os.path.basename(_config['source']).split('-z')[0]
                callback((tile, segment_labels[country]))

            with patch.object(label_module.np, 'int', int, create=True), \
                    patch.object(label_module, 'tilereduce', side_effect=reduce_segments):
                label_module.make_labels(destination, 2, list(segment_labels), classes,
                                         'segmentation', inset_bbox, False)
            labels = np.load(os.path.join(destination, 'labels.npz'))
            self.assertEqual(labels[tile][10, 10], 1)
            self.assertEqual(labels[tile][30, 30], 2)
            with Image.open(os.path.join(destination, 'labels', tile + '.png')) as image:
                self.assertEqual(image.getpixel((10, 10)), label_module.class_color(1))
                self.assertEqual(image.getpixel((30, 30)), label_module.class_color(2))

    def test_convert_coordinates(self):
        """Test for private function _convert_coordinates"""
        # this is mostly a convenience function for handling multiple list wrapping
        # common with GeoJSON coordinate arrays
        self.assertEqual(_convert_coordinates([1024, 512]), [64, 223])
        self.assertEqual(_convert_coordinates([[1024, 512], [3072, 3584]]), [[64, 223], [191, 32]])
        self.assertEqual(_convert_coordinates([[[1024, 512], [3072, 3584]]]), [[[64, 223], [191, 32]]])

    def test_pixel_bbox(self):
        """Test for private function _pixel_bbox"""
        self.assertEqual(_pixel_bbox([1024, 512, 3072, 3584]), [60, 28, 195, 227])

    def test_pixel_bounds_convert(self):
        """Test for private function _pixel_bounds_convert"""
        # ensure x and y edges match
        self.assertEqual(_pixel_bounds_convert((0, 4096)), 255)
        self.assertEqual(_pixel_bounds_convert((0, 0)), 0)
        self.assertEqual(_pixel_bounds_convert((1, 0)), 255)
        self.assertEqual(_pixel_bounds_convert((1, 4096)), 0)

        # test interior point
        self.assertEqual(_pixel_bounds_convert((0, 2048)), 128)
        self.assertEqual(_pixel_bounds_convert((1, 2048)), 127)

    def test_bbox_class(self):
        """Test for private function _bbox_class"""
        bc = _bbox_class(3)
        passing = [0, 0, 1, 1, 3]
        failing = [0, 0, 1, 1, 2]
        self.assertTrue(bc(passing))
        self.assertFalse(bc(failing))

if __name__ == '__main__':
    unittest.main()
