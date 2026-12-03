from unittest.mock import patch

import geopandas as gpd
import numpy as np
import shapely
from geopandas.testing import assert_geodataframe_equal, assert_geoseries_equal
from pandas._testing import assert_frame_equal

from mobility_tools.slope import get_paths_slopes, merge_similar_slopes
from mobility_tools.slope.slope import calc_slope


def test_calc_slope():
    path_elev = [0, 1, 10, 5, 5, 0]
    segment_lengths = np.array([10, 10, 10, 0, 20])
    expected_slopes = np.array([10, 90, -50, np.nan, -25])

    calculated_slopes = calc_slope(path_elev, segment_lengths)
    print(calculated_slopes)

    assert np.allclose(calculated_slopes, expected_slopes, equal_nan=True)


def test_get_paths_slopes(default_test_slope_path, id_col_name):
    with patch('mobility_tools.slope.slope.get_point_elevations') as mock_path_smoothed_elevs:
        mock_path_smoothed_elevs.return_value = [0, 1, 10, 5, 0]

        calculated_slopes_grouped = get_paths_slopes(
            default_test_slope_path, s3settings=None, segment_length=None, id_col=id_col_name
        )['slope'].values

    expected_slopes = np.array([10, 90, -50, -25])

    assert np.allclose(calculated_slopes_grouped, expected_slopes, rtol=1.0e-2)


def test_merge_similar_slopes_similar():
    input_slope_paths = gpd.GeoDataFrame(
        data={
            '@osmId': ['a', 'a', 'a', 'b'],
            'slope': [0.012, 0.013, 0.011, 0.2],
            'segment_length': [10, 10, 10, 10],
            'segment_id': [0, 1, 2, 0],
        },
        geometry=[
            shapely.LineString([(0, 0), (0, 1)]),
            shapely.LineString([(0, 1), (1, 1)]),
            shapely.LineString([(1, 1), (1, 0)]),
            shapely.LineString([(0, 0), (0, 1)]),
        ],
        crs=4326,
    )

    expected = gpd.GeoDataFrame(
        data={'@osmId': ['a', 'b'], 'slope': [0.012, 0.2]},
        geometry=[shapely.LineString([(0, 0), (0, 1), (1, 1), (1, 0)]), shapely.LineString([(0, 0), (0, 1)])],
        crs=4326,
    )

    received = merge_similar_slopes(input_slope_paths, merging_tolerance=0.05, id_col='@osmId')

    assert_geoseries_equal(received.geometry, expected.geometry)
    assert_frame_equal(received[['@osmId', 'slope']], expected[['@osmId', 'slope']], atol=0.01)


def test_no_merge_similar_slopes_with_outlier():
    input_slope_paths = gpd.GeoDataFrame(
        data={
            '@osmId': ['a', 'a', 'a'],
            'slope': [0.012, 0.013, 0.2],
            'segment_length': [10, 10, 10],
            'segment_id': [0, 1, 2],
        },
        geometry=[
            shapely.LineString([(0, 0), (0, 1)]),
            shapely.LineString([(0, 1), (1, 1)]),
            shapely.LineString([(1, 1), (1, 0)]),
        ],
        crs=4326,
    )

    received = merge_similar_slopes(input_slope_paths, merging_tolerance=0.05)

    assert_geodataframe_equal(received, input_slope_paths[['@osmId', 'slope', 'geometry']])
