"""Map, threshold, polygon and membership code for the Hotspot Regions worker.

Pure functions: numpy and shapely in, numpy and shapely out, no server calls.
Every coordinate is in image pixels with the origin at the image's top-left
corner (Girder annotation space): ``x`` to the right, ``y`` down, and pixel
``i`` spanning ``[i, i + 1)``. Annotation coordinates are already in this
space, so nothing here applies the 0.5-pixel shift that scikit-image drawing
needs.

The saved map's geometry (the contract with NimbusImage's scalar map layer,
HOTSPOT_REGIONS_WORKER.md §5.8): ``values[row, col]`` covers
``x in [col * h, (col + 1) * h)`` and ``y in [row * h, (row + 1) * h)``.
"""
import math
from dataclasses import dataclass

import numpy as np

MODES = ['Property hotspot', 'Proximity to tag']
STATISTICS = ['Mean', 'Fraction above cutoff', 'Sum', 'Density']
THRESHOLD_TYPES = [
    'Top percent of tissue',
    'Bottom percent of tissue',
    'Value at least',
    'Value at most',
    'Quantile bands (5)',
]
PERCENT_TYPES = ('Top percent of tissue', 'Bottom percent of tissue')
NUM_BANDS = 5
MAX_GRID_CELLS = 4096

# Accepted spellings of micrometres in a dataset's pixel size.
_UNIT_ALIASES = {'um': 'µm', 'μm': 'µm', 'micron': 'µm', 'microns': 'µm'}


@dataclass
class ScalarGrid:
    """A smoothed map: float32 values, NaN outside the support mask."""
    values: np.ndarray
    h: float

    @property
    def shape(self):
        return self.values.shape

    @property
    def support(self):
        return np.isfinite(self.values)


@dataclass
class Selection:
    """One thresholded region set: ``label`` is ``None`` or ``'band k'``."""
    label: object
    mask: np.ndarray
    cutoff: object


@dataclass
class GridRegion:
    """A thresholded region: ``polygon`` is the simplified outline that is
    drawn; ``outline`` is the exact grid-cell outline, clipped to the image,
    that decides membership and area."""
    polygon: object
    outline: object


@dataclass
class ProximityRegion:
    polygon: object
    seed_indices: np.ndarray


# --- Units -------------------------------------------------------------------

def radius_to_pixels(radius, pixel_size):
    """Convert a radius in µm to pixels using the dataset's pixel size.

    Returns ``(radius_px, unit, um_per_px)``. When the pixel size is missing,
    zero, negative, non-finite or in an unknown unit, the radius is taken as
    pixels: ``(radius, 'px', None)``. The caller warns and puts the unit in
    the output tag, so a result is never silently in the wrong unit.
    """
    from annotation_utilities.units import convert_units

    try:
        unit = pixel_size['unit']
        unit = _UNIT_ALIASES.get(unit, unit)
        um_per_px = float(convert_units(
            {'unit': unit, 'value': float(pixel_size['value'])}, 'µm')['value'])
    except (KeyError, TypeError, ValueError):
        return radius, 'px', None
    if not math.isfinite(um_per_px) or um_per_px <= 0:
        return radius, 'px', None
    return radius / um_per_px, 'µm', um_per_px


# --- Geometry helpers ----------------------------------------------------------

def polygon_centroids(coordinate_lists):
    """Area centroids of many rings at once, as an ``(N, 2)`` array of x, y.

    Each entry is a sequence of ``(x, y)`` vertices, closed or not. A ring with
    no area (a point, a line, repeated vertices) gets the mean of its vertices.
    Vectorized over all vertices: a per-polygon shapely loop is far too slow
    on hundreds of thousands of cells.
    """
    lengths = np.array([len(c) for c in coordinate_lists], dtype=np.int64)
    if len(lengths) == 0:
        return np.zeros((0, 2))
    if (lengths == 0).any():
        raise ValueError('a polygon has no coordinates')
    flat = np.asarray([xy for coords in coordinate_lists for xy in coords],
                      dtype=np.float64).reshape(-1, 2)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    ends = starts + lengths
    owner = np.repeat(np.arange(len(lengths)), lengths)

    # Relative to each ring's first vertex, for precision far from the origin.
    base = flat[starts]
    x = flat[:, 0] - base[owner, 0]
    y = flat[:, 1] - base[owner, 1]
    nxt = np.arange(len(flat)) + 1
    nxt[ends - 1] = starts
    xn, yn = x[nxt], y[nxt]
    cross = x * yn - xn * y
    area2 = np.add.reduceat(cross, starts)
    cx = np.add.reduceat((x + xn) * cross, starts)
    cy = np.add.reduceat((y + yn) * cross, starts)
    mean_x = np.add.reduceat(x, starts) / lengths
    mean_y = np.add.reduceat(y, starts) / lengths

    extent = np.maximum.reduceat(np.abs(np.column_stack([x, y])).max(axis=1),
                                 starts)
    degenerate = np.abs(area2) <= 1e-9 * np.maximum(extent, 1.0) ** 2
    safe = np.where(degenerate, 1.0, area2)
    out_x = np.where(degenerate, mean_x, cx / (3.0 * safe))
    out_y = np.where(degenerate, mean_y, cy / (3.0 * safe))
    return np.column_stack([out_x + base[:, 0], out_y + base[:, 1]])


def exterior_coordinates(polygon):
    """Annotation coordinates of a polygon's exterior ring.

    NimbusImage polygons are a single ring, so holes are not drawn; membership
    is still computed against the full polygon, holes included.
    """
    return [{'x': float(x), 'y': float(y)} for x, y in polygon.exterior.coords]


def _polygon_parts(geometry):
    """The non-empty Polygons in any geometry."""
    from shapely.geometry import Polygon

    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    parts = []
    for part in getattr(geometry, 'geoms', []):
        parts.extend(_polygon_parts(part))
    return parts


def points_in_polygons(polygons, points):
    """For each polygon, the sorted indices of the points it covers.

    A point on an outline counts (``covers``), and a point covered by several
    polygons (on the edge two neighbouring regions share) goes to the first,
    so the memberships stay disjoint. A point in a hole is not covered. Uses
    one STRtree over the points, not a test per cell.
    """
    import shapely

    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not polygons:
        return []
    if len(points) == 0:
        return [np.zeros(0, dtype=np.int64) for _ in polygons]
    tree = shapely.STRtree(shapely.points(points))
    taken = np.zeros(len(points), dtype=bool)
    out = []
    for polygon in polygons:
        idx = np.asarray(tree.query(polygon, predicate='covers'),
                         dtype=np.int64)
        idx = np.sort(idx[~taken[idx]])
        taken[idx] = True
        out.append(idx)
    return out


# --- Property mode: smoothing ----------------------------------------------------

def grid_spacing(sigma_px, size_x, size_y, max_cells=MAX_GRID_CELLS):
    """Grid cell size: a quarter of sigma, coarsened so the long side of the
    image fits in ``max_cells`` cells."""
    return max(sigma_px / 4.0, max(size_x, size_y) / float(max_cells))


def _lone_cell_peak(s):
    """The peak of ``gaussian_filter`` applied to one count, at width ``s``
    grid cells (as the map is computed: default truncation, zero padding)."""
    from scipy.ndimage import gaussian_filter

    half = int(4.0 * s + 0.5) + 1
    impulse = np.zeros((2 * half + 1, 2 * half + 1))
    impulse[half, half] = 1.0
    return float(gaussian_filter(impulse, s, mode='constant').max())


def smooth_map(points, values, sigma_px, size_x, size_y, statistic='Mean',
               cutoff=0.0, pixel_area=1.0):
    """Smooth a per-cell statistic over the image (HOTSPOT_REGIONS_WORKER §4.1).

    - ``points``: ``(N, 2)`` cell centroids (x, y) in image pixels.
    - ``values``: ``(N,)`` finite values; ignored (may be ``None``) for
      ``Density``.
    - ``pixel_area``: area of one pixel in the output unit (µm² per px², or 1
      when the scale is unknown), for ``Density`` and ``Sum``.

    Returns a ``ScalarGrid`` covering the whole image whose values are float32,
    ``NaN`` outside the support mask (where less than half a lone cell's
    kernel peak lies nearby) and finite inside. Density and Sum are corrected
    for the part of the kernel that falls outside the image.
    """
    from scipy.ndimage import gaussian_filter

    if statistic not in STATISTICS:
        raise ValueError(f'Unknown statistic {statistic!r}')
    if not (sigma_px > 0 and math.isfinite(sigma_px)):
        raise ValueError('The radius must be a positive number')
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h = grid_spacing(sigma_px, size_x, size_y)
    rows = max(1, int(math.ceil(size_y / h)))
    cols = max(1, int(math.ceil(size_x / h)))

    col = np.floor(points[:, 0] / h).astype(np.int64)
    row = np.floor(points[:, 1] / h).astype(np.int64)
    inside = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
    flat_index = row[inside] * cols + col[inside]

    s = sigma_px / h
    count = np.bincount(flat_index, minlength=rows * cols).astype(
        np.float64).reshape(rows, cols)
    smoothed_count = gaussian_filter(count, s, mode='constant')
    del count
    # Edge correction: the share of each grid cell's kernel that falls inside
    # the image (the last row and column may be partly outside it). Cells
    # beyond the image are unobserved, not empty, so Density and Sum are
    # divided by it; Mean's ratio cancels it already.
    inside_rows = np.clip((size_y - np.arange(rows) * h) / h, 0.0, 1.0)
    inside_cols = np.clip((size_x - np.arange(cols) * h) / h, 0.0, 1.0)
    kernel_inside = gaussian_filter(np.outer(inside_rows, inside_cols), s,
                                    mode='constant')
    with np.errstate(divide='ignore', invalid='ignore'):
        corrected_count = np.where(kernel_inside > 0,
                                   smoothed_count / kernel_inside, 0.0)
    # Half of a lone cell's peak, from the discrete kernel: once the grid is
    # coarsened far beyond sigma, the continuous 1 / (2 pi s^2) exceeds it.
    support = corrected_count >= 0.5 * _lone_cell_peak(s)

    if statistic == 'Density':
        result = corrected_count / (h * h * pixel_area)
    else:
        weights = np.asarray(values, dtype=np.float64).reshape(-1)[inside]
        if statistic == 'Fraction above cutoff':
            weights = (weights >= cutoff).astype(np.float64)
        total = np.bincount(flat_index, weights=weights,
                            minlength=rows * cols).reshape(rows, cols)
        smoothed_total = gaussian_filter(total, s, mode='constant')
        del total
        if statistic == 'Sum':
            with np.errstate(divide='ignore', invalid='ignore'):
                result = np.where(kernel_inside > 0,
                                  smoothed_total / kernel_inside, 0.0)
            result = result / (h * h * pixel_area)
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                result = smoothed_total / smoothed_count
            # A kernel-weighted mean lies within the values it averages; the
            # clip only removes floating-point overshoot.
            if len(weights):
                result = np.clip(result, weights.min(), weights.max())

    out = np.full((rows, cols), np.nan, dtype=np.float32)
    with np.errstate(over='ignore'):
        out[support] = result[support].astype(np.float32)
    if np.isinf(out).any() or (np.isnan(out) & support).any():
        raise ValueError(
            'The smoothed values do not fit in float32 (above about 3.4e38); '
            'rescale the property before mapping it.')
    return ScalarGrid(values=out, h=h)


# --- Thresholds --------------------------------------------------------------------

def pooled_percentiles(arrays):
    """The 0th..100th percentiles of the finite values of every array, pooled.

    Computed from the float32 values that are saved (as doubles), so a cutoff
    at a stored percentile compares the way the map layer compares it.
    """
    finite = [np.asarray(a, dtype=np.float32).ravel() for a in arrays]
    finite = [a[np.isfinite(a)] for a in finite]
    pooled = np.concatenate(finite) if finite else np.zeros(0, np.float32)
    if pooled.size == 0:
        raise ValueError('The map has no values')
    result = np.percentile(pooled.astype(np.float64), np.arange(101))
    result = np.maximum.accumulate(result)  # guard against 1-ulp lerp dips
    return [float(v) for v in result]


def value_at_percentile(percentiles, percent):
    """The value at ``percent`` (0..100), interpolating the stored whole
    percentiles the way the map layer's panel does."""
    lower = int(math.floor(percent))
    fraction = percent - lower
    if fraction == 0:
        return percentiles[lower]
    return percentiles[lower] + fraction * (
        percentiles[lower + 1] - percentiles[lower])


def check_threshold(threshold_type, threshold):
    """The threshold as a float; a percent type needs (0, 100]. The one
    place this rule lives (the settings parser calls it too)."""
    if isinstance(threshold, bool) or threshold is None:
        raise ValueError(f'Threshold must be a number, got {threshold!r}')
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        raise ValueError(f'Threshold must be a number, got {threshold!r}')
    if not math.isfinite(value):
        raise ValueError(f'Threshold must be a finite number, got {threshold!r}')
    if threshold_type in PERCENT_TYPES and not 0 < value <= 100:
        raise ValueError(
            f'Threshold must be a percent above 0 and at most 100 for '
            f'{threshold_type!r}, got {threshold!r}')
    return value


def select_regions(values, threshold_type, threshold, percentiles):
    """Threshold a map into one boolean mask, or five for quantile bands.

    Comparisons are inclusive (``>=`` / ``<=``) and are made in double
    precision against the float32 values, as the map layer's preview does.
    Grid cells outside the support (NaN) are never selected.
    """
    if threshold_type not in THRESHOLD_TYPES:
        raise ValueError(f'Unknown threshold type {threshold_type!r}')
    v = np.asarray(values, dtype=np.float32).astype(np.float64)
    finite = np.isfinite(v)
    with np.errstate(invalid='ignore'):
        if threshold_type == 'Quantile bands (5)':
            step = 100 // NUM_BANDS
            edges = [percentiles[100 - step * k] for k in range(NUM_BANDS + 1)]
            selections = []
            for k in range(1, NUM_BANDS + 1):
                high, low = edges[k - 1], edges[k]
                mask = finite & (v >= low)
                if k > 1:
                    mask &= v < high
                selections.append(Selection(f'band {k}', mask, (low, high)))
            return selections

        t = check_threshold(threshold_type, threshold)
        if threshold_type == 'Top percent of tissue':
            cutoff = value_at_percentile(percentiles, 100 - t)
            mask = finite & (v >= cutoff)
        elif threshold_type == 'Bottom percent of tissue':
            cutoff = value_at_percentile(percentiles, t)
            mask = finite & (v <= cutoff)
        elif threshold_type == 'Value at least':
            cutoff = t
            mask = finite & (v >= cutoff)
        else:
            cutoff = t
            mask = finite & (v <= cutoff)
    return [Selection(None, mask, cutoff)]


def selected_percent(arrays, masks):
    """The percent of tissue (finite grid cells, pooled) that ``masks``
    select. Differs from a requested percent when values tie at the cutoff."""
    tissue = sum(int(np.isfinite(np.asarray(a)).sum()) for a in arrays)
    chosen = sum(int(np.asarray(m).sum()) for m in masks)
    return 100.0 * chosen / tissue if tissue else 0.0


# --- Polygons ---------------------------------------------------------------------

def masks_to_regions(masks, h, bounds=None, min_area_px=0.0):
    """Regions of one location's masks, one list of ``GridRegion`` per mask.

    The masks must be disjoint (quantile bands, or a single selection). Every
    4-connected region of a mask is traced exactly along its grid cells'
    edges (cell ``(row, col)`` covers image pixels ``[col * h, (col + 1) * h)``
    in x, rows likewise in y: the saved map's geometry), then clipped to
    ``bounds`` (``(minx, miny, maxx, maxy)``, the image), since the grid's
    last row and column may reach past the image. That exact ``outline``
    decides membership and area, so a cell is a member exactly when its grid
    cell is selected, and regions under ``min_area_px`` are dropped.

    The drawn ``polygon`` is the outlines of the whole location simplified
    together (``shapely.coverage_simplify``, tolerance ``h``), which smooths
    the staircases but keeps shared edges shared. A region that simplifying
    shrinks by more than a quarter (a lone grid cell becomes a triangle) is
    drawn with its exact outline instead.
    """
    import rasterio.features
    import shapely
    from affine import Affine
    from shapely.geometry import box, shape

    groups = [[] for _ in masks]
    labels = None
    for k, mask in enumerate(masks, start=1):
        mask = np.asarray(mask, dtype=bool)
        if labels is None:
            labels = np.zeros(mask.shape, dtype=np.int32)
        if (labels[mask] != 0).any():
            raise ValueError('masks_to_regions needs disjoint masks')
        labels[mask] = k
    if labels is None or not labels.any():
        return groups

    transform = Affine(h, 0.0, 0.0, 0.0, h, 0.0)
    clip = box(*bounds) if bounds is not None else None
    owners, outlines = [], []
    for geometry, value in rasterio.features.shapes(
            labels, mask=labels > 0, connectivity=4, transform=transform):
        outline = shape(geometry)
        if clip is not None:
            outline = outline.intersection(clip)
        for part in _polygon_parts(outline):
            if part.area > 0:
                owners.append(int(value) - 1)
                outlines.append(part)
    if not outlines:
        return groups
    simplified = shapely.coverage_simplify(
        np.array(outlines, dtype=object), h)
    for owner, outline, drawn in zip(owners, outlines, simplified):
        if outline.area < min_area_px:
            continue
        parts = _polygon_parts(shapely.make_valid(drawn))
        polygon = max(parts, key=lambda p: p.area) if parts else None
        if polygon is None or polygon.area < 0.75 * outline.area:
            polygon = outline
        groups[owner].append(GridRegion(polygon=polygon, outline=outline))
    return groups


def masks_to_polygons(masks, h, bounds=None, min_area_px=0.0):
    """The drawn polygons of ``masks_to_regions``, one list per mask."""
    return [[region.polygon for region in group]
            for group in masks_to_regions(masks, h, bounds, min_area_px)]


def raster_to_polygons(mask, h, bounds=None, min_area_px=0.0):
    """``masks_to_polygons`` for a single mask."""
    return masks_to_polygons([mask], h, bounds, min_area_px)[0]


# --- Proximity mode -------------------------------------------------------------------

def proximity_regions(seed_geometries, radius_px, min_seeds=1, min_area_px=0.0,
                      bounds=None):
    """Connected regions within ``radius_px`` of any seed (§4.2).

    ``seed_geometries`` are shapely Points or Polygons. Returns one
    ``ProximityRegion`` per connected part of the union of the buffered seeds,
    clipped to ``bounds`` (``(minx, miny, maxx, maxy)``, the image) when
    given, with the indices of the seeds it touches, dropping parts with fewer
    than ``min_seeds`` seeds or less than ``min_area_px`` area. Exact
    polygons: no grid is involved.
    """
    import shapely
    from shapely.geometry import box

    if not seed_geometries:
        return []
    geometries = np.asarray(seed_geometries, dtype=object)
    buffers = shapely.buffer(geometries, radius_px, quad_segs=8)
    union = shapely.union_all(buffers)
    if bounds is not None:
        union = union.intersection(box(*bounds))
    parts = _polygon_parts(union)
    if not parts:
        return []
    # A seed counts for the region it touches: on the clipped edge, or mostly
    # outside the image, it still belongs to the region it grew. A seed
    # touching two parts (the clip split its buffer) counts for the first.
    tree = shapely.STRtree(parts)
    seed_idx, part_idx = tree.query(geometries, predicate='intersects')
    order = np.lexsort((part_idx, seed_idx))
    seed_idx, part_idx = seed_idx[order], part_idx[order]
    first = np.unique(seed_idx, return_index=True)[1]
    seed_idx, part_idx = seed_idx[first], part_idx[first]
    regions = []
    for p, part in enumerate(parts):
        seeds = np.sort(seed_idx[part_idx == p])
        if len(seeds) < min_seeds or part.area < min_area_px:
            continue
        regions.append(ProximityRegion(part, seeds))
    return regions
