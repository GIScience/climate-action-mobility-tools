import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.ops import linemerge

from mobility_tools.settings import S3Settings
from mobility_tools.slope.pmtiles_io import get_point_elevations
from mobility_tools.slope.utils import paths_lines_to_points, points_to_lines, segmentize_paths

log = logging.getLogger(__name__)


def get_paths_slopes(
    paths: gpd.GeoDataFrame,
    s3settings: S3Settings,
    segment_length: float | None = 10.0,
    id_col: str = '@osmId',
) -> gpd.GeoDataFrame:
    """
    Calculate slope for paths segments.
    Args:
    - paths: GeoDataFrame with LineString geometries and OSM ID column (defined by id_col argument)
    - s3settings: S3Settings object with S3 connection settings and PMTiles info.
    - segment_length: Non-negative, non-zero length in meters for segmentizing paths. If no segmentizing is desired, supply `None`.
    - id_col: Column name of OSM ID. Default is '@osmId'.
    Returns:
    - GeoDataFrame with LineString segments and their slope values (unit: percentage).
        columns = [<id_col>, 'segment_length', 'slope', 'segment_id', 'geometry']
    """
    log.info('Computing slopes for paths')

    estimated_utm = paths.estimate_utm_crs()

    log.debug('Projecting then re-projecting paths and segmentizing')
    if segment_length is not None:
        if segment_length <= 0:
            raise ValueError('segment_length cannot be smaller or equal than 0')
        paths = segmentize_paths(paths, estimated_utm, segment_length)

    log.debug('Converting paths to points to get elevations')
    paths_pts_wid = paths_lines_to_points(paths, id_col)

    log.debug('Getting elevations for path points from PMTiles')
    paths_pts_wid['smoothed_elevation'] = get_point_elevations(
        s3settings, points=paths_pts_wid[['x', 'y']]
    )  # todo: think again input it as pd.Series or array

    log.debug('Reconstructing path segments and calculating slopes')
    paths_segments = get_segments_slopes_from_points(paths_pts_wid, estimated_utm, id_col)

    return paths_segments


def get_segments_slopes_from_points(
    paths_pts_elevations: pd.DataFrame, estimated_utm: CRS, id_col: str = '@osmId'
) -> gpd.GeoDataFrame:
    """
    re-group path points to path segments, to calculate their slopes
    :param paths_pts_elevations: DataFrame.columns = [id_col, 'smoothed_elevation', 'x', 'y']
    :param estimated_utm: projected crs to calculate segment length correctly (unit: meter)
    :param id_col: Column name of OSM ID. Default is '@osmId'.
    :return:
        GeoDataFrame with LineString segments and their slope values  (unit: percentage).
    """
    paths_segments = []
    for path_id, path_pts_info in paths_pts_elevations.groupby(id_col):
        # Create LineString segments and calculate lengths
        segments = points_to_lines(path_pts_info[['x', 'y']].values, estimated_utm, crs='EPSG:4326', length=True)
        segments.insert(0, id_col, path_id)
        # Calculate slope
        segments['slope'] = calc_slope(path_pts_info['smoothed_elevation'].values, segments['segment_length'].values)

        segments = segments[segments['segment_length'] > 0].reset_index(drop=True)
        segments['segment_id'] = segments.index.values
        paths_segments.append(segments)

    paths_segments = pd.concat(paths_segments, ignore_index=True)

    return paths_segments


def calc_slope(path_elev: list | np.ndarray, segment_lengths: np.ndarray) -> np.ndarray:
    if isinstance(path_elev, list):
        path_elev = np.asarray(path_elev)

    segment_slopes = 100 * np.divide(
        (path_elev[1:] - path_elev[:-1]),
        segment_lengths,
        out=np.full(segment_lengths.shape, fill_value=np.nan, dtype=float),
        where=segment_lengths != 0,
    )

    return segment_slopes


def merge_similar_slopes(
    paths: gpd.GeoDataFrame, merging_tolerance: float = 1.0, id_col: str = '@osmId'
) -> gpd.GeoDataFrame:
    """
    Merge path segments with similar slopes into one segment.
    Args:
        - paths: GeoDataFrame got from `get_paths_slopes`, including LineString geometries and at least the following columns:
            - OSM ID column (defined by id_col argument)
            - 'slope': slope values for each segment
            - 'segment_length': length of each segment in meters
        - merging_tolerance: Non-negative, non-zero slope difference threshold for merging segments. Unit: percentage.
            Default is 1.0 (1% slope difference). Segments with slope difference <= this threshold will be merged.
        - id_col: Column name of OSM ID. Default is '@osmId'.
    Returns:
        - GeoDataFrame with merged LineString segments, OSM IDs, and their slope values.
            columns = [<id_col>, 'slope', 'geometry']
    """
    log.info('Merging similar slopes')

    path_ids = paths[id_col]

    weighted_slope_sums = (paths['slope'] * paths['segment_length']).groupby(path_ids, sort=False).sum()
    mean_slope = weighted_slope_sums / paths['segment_length'].groupby(path_ids, sort=False).sum()

    slope_deviation = (paths['slope'] - path_ids.map(mean_slope)).abs()
    mergeable_unique_ids = (slope_deviation <= merging_tolerance).groupby(path_ids, sort=False).all()
    mergeable_unique_ids &= path_ids.groupby(path_ids, sort=False).size() > 1  # single-segment paths stay as they are

    is_mergeable = path_ids.map(mergeable_unique_ids).to_numpy()

    # One linemerge per mergeable path, everything else untouched
    merged_geoms = (
        paths.loc[is_mergeable].groupby(id_col, sort=False).geometry.apply(lambda geoms: linemerge(geoms.to_numpy()))
    )
    log.debug('Getting reconstituted paths')
    reconstituted_paths = gpd.GeoDataFrame(
        data={id_col: merged_geoms.index, 'slope': mean_slope.loc[merged_geoms.index].to_numpy()},
        geometry=merged_geoms.to_numpy(),
        crs=paths.crs,
    )
    smoothed_paths = pd.concat(
        [
            reconstituted_paths,
            paths.loc[~is_mergeable, [id_col, 'slope', 'geometry']],  # just keep the three columns for concat
        ],
        ignore_index=True,
    ).reset_index(drop=True)

    return gpd.GeoDataFrame(smoothed_paths, geometry='geometry', crs=paths.crs)
