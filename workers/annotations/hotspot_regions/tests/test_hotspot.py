"""Tests of the pure map, threshold, polygon and membership code (hotspot.py).

Spec: NimbusImage codebaseDocumentation/HOTSPOT_REGIONS_WORKER.md, §4 and §6.
Coordinates are image pixels with the origin at the top-left corner of the
image (Girder annotation space), x to the right and y down.
"""
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

import hotspot


def jittered_grid(x0, x1, y0, y1, spacing, rng, jitter=0.3):
    xs = np.arange(x0 + spacing / 2, x1, spacing)
    ys = np.arange(y0 + spacing / 2, y1, spacing)
    gx, gy = np.meshgrid(xs, ys)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    points += rng.uniform(-jitter, jitter, points.shape) * spacing
    return points


def two_blob_field(rng):
    """Small cells (value ~10) everywhere, large cells (100) in two disks."""
    points = jittered_grid(0, 1000, 0, 1000, 10, rng)
    values = 10 + rng.normal(0, 0.5, len(points))
    centers = [(250.0, 250.0), (720.0, 700.0)]
    for cx, cy in centers:
        inside = np.hypot(points[:, 0] - cx, points[:, 1] - cy) < 170
        values[inside] = 100
    return points, values, centers


def property_regions(points, values, sigma, threshold_type, threshold,
                     statistic='Mean', size=(1000, 1000), cutoff=0.0):
    grid = hotspot.smooth_map(points, values, sigma, size[0], size[1],
                              statistic=statistic, cutoff=cutoff)
    percentiles = hotspot.pooled_percentiles([grid.values])
    selections = hotspot.select_regions(grid.values, threshold_type,
                                        threshold, percentiles)
    polygons = [hotspot.raster_to_polygons(s.mask, grid.h) for s in selections]
    return grid, percentiles, selections, polygons


# --- 1. Property hotspots ---------------------------------------------------

def test_two_blobs_of_large_cells_give_two_polygons_on_the_blobs():
    rng = np.random.default_rng(1)
    points, values, centers = two_blob_field(rng)
    _, _, selections, polygons = property_regions(
        points, values, 20, 'Top percent of tissue', 20)
    assert len(selections) == 1
    regions = polygons[0]
    assert len(regions) == 2
    found = sorted((p.centroid.x, p.centroid.y) for p in regions)
    for (fx, fy), (cx, cy) in zip(found, sorted(centers)):
        assert math.hypot(fx - cx, fy - cy) < 15


def test_dense_patch_is_found_and_empty_background_is_never_selected():
    rng = np.random.default_rng(2)
    sparse = jittered_grid(0, 700, 0, 1000, 20, rng)
    sparse = sparse[~((sparse[:, 0] > 300) & (sparse[:, 0] < 500)
                      & (sparse[:, 1] > 300) & (sparse[:, 1] < 500))]
    patch = jittered_grid(300, 500, 300, 500, 5, rng)
    points = np.vstack([sparse, patch])

    _, _, _, polygons = property_regions(
        points, None, 15, 'Top percent of tissue', 5, statistic='Density')
    assert len(polygons[0]) == 1
    region = polygons[0][0]
    assert region.intersects(Point(400, 400))
    assert region.bounds[0] > 270 and region.bounds[2] < 530

    # x > 700 holds no cells: it is background, not "low density" tissue.
    _, _, _, bottom = property_regions(
        points, None, 15, 'Bottom percent of tissue', 50, statistic='Density')
    background = Polygon([(740, 0), (1000, 0), (1000, 1000), (740, 1000)])
    assert bottom[0]
    for region in bottom[0]:
        assert region.intersection(background).area == 0


def test_density_is_in_cells_per_area_unit():
    rng = np.random.default_rng(3)
    # One cell per 10x10 px = 0.01 cells/px^2; at 2 um/px a pixel is 4 um^2.
    points = jittered_grid(0, 1000, 0, 1000, 10, rng, jitter=0.0)
    grid = hotspot.smooth_map(points, None, 30, 1000, 1000,
                              statistic='Density', pixel_area=4.0)
    centre = grid.values[grid.shape[0] // 2, grid.shape[1] // 2]
    assert centre == pytest.approx(0.01 / 4.0, rel=0.02)


def test_sum_is_value_per_area_unit():
    rng = np.random.default_rng(4)
    points = jittered_grid(0, 1000, 0, 1000, 10, rng, jitter=0.0)
    values = np.full(len(points), 3.0)
    grid = hotspot.smooth_map(points, values, 30, 1000, 1000,
                              statistic='Sum', pixel_area=1.0)
    centre = grid.values[grid.shape[0] // 2, grid.shape[1] // 2]
    assert centre == pytest.approx(0.03, rel=0.02)


def test_mean_is_the_local_average_and_cancels_edges():
    rng = np.random.default_rng(5)
    points = jittered_grid(0, 400, 0, 400, 10, rng)
    values = np.full(len(points), 7.0)
    grid = hotspot.smooth_map(points, values, 20, 400, 400)
    finite = grid.values[np.isfinite(grid.values)]
    # Corners and edges see fewer cells; the ratio is still exactly 7.
    assert np.allclose(finite, 7.0, rtol=1e-5)


# --- 3. Membership ignores the cell's own value -----------------------------

def test_membership_is_by_region_not_by_the_cells_own_value():
    rng = np.random.default_rng(1)
    points, values, centers = two_blob_field(rng)
    small_inside = np.array([[centers[0][0] + 3, centers[0][1] - 4]])
    large_outside = np.array([[900.0, 100.0]])
    points = np.vstack([points, small_inside, large_outside])
    values = np.concatenate([values, [1.0], [100.0]])
    _, _, _, polygons = property_regions(
        points, values, 20, 'Top percent of tissue', 20)
    members = hotspot.points_in_polygons(polygons[0], points)
    all_members = set(np.concatenate(members).tolist())
    assert len(points) - 2 in all_members
    assert len(points) - 1 not in all_members


def test_each_point_belongs_to_at_most_one_region_and_matches_contains():
    rng = np.random.default_rng(6)
    polys = [Point(200, 200).buffer(80), Point(600, 600).buffer(120)]
    pts = rng.uniform(0, 800, (5000, 2))
    members = hotspot.points_in_polygons(polys, pts)
    for poly, idx in zip(polys, members):
        expected = [i for i, (x, y) in enumerate(pts)
                    if poly.contains(Point(x, y))]
        assert sorted(idx.tolist()) == expected


# --- 4. Quantile bands -------------------------------------------------------

def test_quantile_bands_are_five_disjoint_fifths_of_the_tissue():
    rng = np.random.default_rng(7)
    points = jittered_grid(0, 1000, 0, 500, 10, rng)
    values = points[:, 0].copy()  # a gradient: bands are vertical stripes
    grid, percentiles, selections, polygons = property_regions(
        points, values, 15, 'Quantile bands (5)', 0, size=(1000, 500))
    assert [s.label for s in selections] == [
        'band 1', 'band 2', 'band 3', 'band 4', 'band 5']
    support = np.isfinite(grid.values)
    total = support.sum()
    union = np.zeros_like(support)
    for selection in selections:
        assert not (union & selection.mask).any()
        union |= selection.mask
        assert selection.mask.sum() / total == pytest.approx(0.2, abs=0.02)
    assert (union == support).all()
    # Band 1 is the highest values (the paper's "Area 1"): the right stripe.
    assert polygons[0][0].centroid.x > polygons[4][0].centroid.x


def test_band_polygons_do_not_overlap_and_each_cell_is_in_one_band():
    rng = np.random.default_rng(7)
    points = jittered_grid(0, 1000, 0, 500, 10, rng)
    grid, percentiles, selections, _ = property_regions(
        points, points[:, 0] + 30 * np.sin(points[:, 1] / 40), 15,
        'Quantile bands (5)', 0, size=(1000, 500))
    groups = hotspot.masks_to_polygons([s.mask for s in selections], grid.h)
    assert len(groups) == 5 and all(groups)
    flat = [p for group in groups for p in group]
    for i, a in enumerate(flat):
        assert a.is_valid
        for b in flat[i + 1:]:
            assert a.intersection(b).area < 1e-6
    # The bands still cover the tissue (the support), up to simplification.
    support_area = grid.support.sum() * grid.h ** 2
    assert sum(p.area for p in flat) == pytest.approx(support_area, rel=0.02)
    members = hotspot.points_in_polygons(flat, points)
    hits = np.concatenate(members)
    assert len(hits) == len(set(hits.tolist()))


def test_masks_must_be_disjoint():
    mask = np.ones((4, 4), bool)
    with pytest.raises(ValueError, match='disjoint'):
        hotspot.masks_to_polygons([mask, mask], 1.0)


def test_hotspots_one_cell_apart_stay_separate_and_disjoint():
    mask = np.zeros((30, 30), bool)
    mask[5:25, 5:14] = True
    mask[5:25, 15:25] = True  # one empty column between them
    polys = hotspot.raster_to_polygons(mask, 3.0)
    assert len(polys) == 2
    assert polys[0].intersection(polys[1]).area == 0


# --- Thresholds and percentiles ---------------------------------------------

def test_top_percent_uses_the_stored_percentile_as_its_cutoff():
    rng = np.random.default_rng(8)
    points = jittered_grid(0, 500, 0, 500, 10, rng)
    values = rng.uniform(0, 1, len(points))
    grid = hotspot.smooth_map(points, values, 15, 500, 500)
    percentiles = hotspot.pooled_percentiles([grid.values])
    (selection,) = hotspot.select_regions(
        grid.values, 'Top percent of tissue', 20, percentiles)
    assert selection.cutoff == percentiles[80]
    finite = np.isfinite(grid.values)
    assert (selection.mask == (finite & (grid.values >= percentiles[80]))).all()

    (bottom,) = hotspot.select_regions(
        grid.values, 'Bottom percent of tissue', 30, percentiles)
    assert bottom.cutoff == percentiles[30]
    assert (bottom.mask == (finite & (grid.values <= percentiles[30]))).all()


def test_value_thresholds_are_inclusive():
    values = np.array([[np.nan, 1.0, 2.0], [2.0, 3.0, np.nan]], np.float32)
    percentiles = hotspot.pooled_percentiles([values])
    (at_least,) = hotspot.select_regions(values, 'Value at least', 2,
                                         percentiles)
    assert at_least.mask.tolist() == [[False, False, True], [True, True, False]]
    (at_most,) = hotspot.select_regions(values, 'Value at most', 2, percentiles)
    assert at_most.mask.tolist() == [[False, True, True], [True, False, False]]


def test_percentiles_are_101_non_decreasing_values_of_the_float32_map():
    values = np.array([[0.1, 0.2, np.nan], [0.3, 0.7, 0.7]], np.float32)
    percentiles = hotspot.pooled_percentiles([values, values[:1]])
    assert len(percentiles) == 101
    assert all(isinstance(p, float) for p in percentiles)
    assert all(b >= a for a, b in zip(percentiles, percentiles[1:]))
    assert percentiles[0] == float(np.float32(0.1))
    assert percentiles[100] == float(np.float32(0.7))  # not 0.7 as a double


def test_fractional_percent_interpolates_the_stored_percentiles():
    percentiles = [float(i) for i in range(101)]
    assert hotspot.value_at_percentile(percentiles, 87.5) == 87.5
    assert hotspot.value_at_percentile(percentiles, 80) == 80.0


@pytest.mark.parametrize('threshold', [0, -5, 100.5, float('nan')])
def test_percent_threshold_outside_0_to_100_is_refused(threshold):
    values = np.ones((3, 3), np.float32)
    with pytest.raises(ValueError, match='Threshold'):
        hotspot.select_regions(values, 'Top percent of tissue', threshold,
                               hotspot.pooled_percentiles([values]))


# --- 5, 13. Proximity and colonies ------------------------------------------

def cluster(cx, cy, n=5, spread=5.0):
    return [Point(cx + spread * math.cos(a), cy + spread * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def test_proximity_clusters_farther_than_two_radii_are_separate():
    seeds = cluster(100, 100) + cluster(400, 100)
    regions = hotspot.proximity_regions(seeds, 50)
    assert len(regions) == 2
    assert sorted(len(r.seed_indices) for r in regions) == [5, 5]


def test_proximity_clusters_closer_than_two_radii_merge():
    seeds = cluster(100, 100) + cluster(180, 100)
    regions = hotspot.proximity_regions(seeds, 50)
    assert len(regions) == 1
    assert len(regions[0].seed_indices) == 10


def test_min_seed_cells_drops_a_lone_seed():
    seeds = cluster(100, 100) + [Point(600, 600)]
    regions = hotspot.proximity_regions(seeds, 50, min_seeds=2)
    assert len(regions) == 1
    assert 5 not in regions[0].seed_indices


def test_polygon_seeds_are_buffered_by_their_outline():
    seed = Polygon([(100, 100), (300, 100), (300, 120), (100, 120)])
    (region,) = hotspot.proximity_regions([seed], 30)
    assert region.polygon.contains(Point(290, 145))  # 25 px from the edge
    assert not region.polygon.contains(Point(290, 155))  # 35 px away


def test_colonies_are_one_region_per_chain_of_cells():
    rng = np.random.default_rng(9)
    chain_a = [Point(100 + 25 * i, 100) for i in range(8)]  # 25 px steps
    chain_b = [Point(100 + 25 * i, 400) for i in range(5)]
    lone = [Point(700, 700)]
    seeds = chain_a + chain_b + lone
    rng.shuffle(seeds)
    regions = hotspot.proximity_regions(seeds, 15, min_seeds=2)
    sizes = sorted(len(r.seed_indices) for r in regions)
    assert sizes == [5, 8]


def test_min_region_area_drops_small_proximity_regions():
    seeds = cluster(100, 100) + [Point(600, 600)]
    regions = hotspot.proximity_regions(seeds, 20, min_area_px=1500)
    assert len(regions) == 1  # pi * 20^2 = 1257 < 1500


# --- 6. Holes ----------------------------------------------------------------

def test_annulus_hotspot_keeps_its_hole_for_membership_and_draws_exterior():
    rng = np.random.default_rng(10)
    points = jittered_grid(0, 1000, 0, 1000, 10, rng)
    r = np.hypot(points[:, 0] - 500, points[:, 1] - 500)
    values = np.where((r > 150) & (r < 300), 100.0, 10.0)
    _, _, _, polygons = property_regions(points, values, 15,
                                         'Value at least', 55)
    (ring,) = polygons[0]
    assert len(ring.interiors) == 1
    centre = np.array([[500.0, 500.0], [500.0, 270.0]])
    (members,) = hotspot.points_in_polygons([ring], centre)
    assert members.tolist() == [1]

    coords = hotspot.exterior_coordinates(ring)
    assert len(coords) == len(ring.exterior.coords)
    assert set(coords[0]) == {'x', 'y'}
    drawn = Polygon([(c['x'], c['y']) for c in coords])
    assert drawn.contains(Point(500, 500))  # the drawn blob covers the hole


# --- Polygon geometry ---------------------------------------------------------

def test_polygons_are_placed_in_image_pixels():
    h = 4.0
    mask = np.zeros((50, 50), bool)
    mask[10:20, 30:40] = True  # x in [120, 160), y in [40, 80)
    (poly,) = hotspot.raster_to_polygons(mask, h)
    minx, miny, maxx, maxy = poly.bounds
    assert minx == pytest.approx(120, abs=h)
    assert maxx == pytest.approx(160, abs=h)
    assert miny == pytest.approx(40, abs=h)
    assert maxy == pytest.approx(80, abs=h)
    assert poly.area == pytest.approx(40 * 40, rel=0.15)


def test_regions_touching_the_grid_edge_are_closed_polygons():
    mask = np.zeros((20, 20), bool)
    mask[:5, :5] = True
    (poly,) = hotspot.raster_to_polygons(mask, 1.0)
    assert poly.is_valid
    assert poly.bounds[0] == pytest.approx(0, abs=1)


def test_min_region_area_drops_small_raster_regions():
    mask = np.zeros((40, 40), bool)
    mask[2:4, 2:4] = True
    mask[20:35, 20:35] = True
    polys = hotspot.raster_to_polygons(mask, 2.0, min_area_px=100)
    assert len(polys) == 1


def test_empty_selection_gives_no_polygons():
    assert hotspot.raster_to_polygons(np.zeros((10, 10), bool), 1.0) == []


# --- Grid --------------------------------------------------------------------

def test_grid_is_a_quarter_sigma_but_at_most_4096_cells_long():
    assert hotspot.grid_spacing(40, 1000, 800) == 10
    h = hotspot.grid_spacing(4, 100000, 20000)
    assert math.ceil(100000 / h) <= 4096


def test_map_covers_the_whole_image_not_the_cell_bounding_box():
    points = np.array([[100.0, 100.0], [110.0, 105.0]])
    grid = hotspot.smooth_map(points, None, 20, 1000, 600,
                              statistic='Density')
    assert grid.shape == (math.ceil(600 / grid.h), math.ceil(1000 / grid.h))
    assert grid.values.dtype == np.float32


def test_support_mask_is_nan_outside_and_finite_inside():
    points = np.array([[100.0, 100.0]])
    grid = hotspot.smooth_map(points, np.array([5.0]), 20, 1000, 1000)
    finite = np.isfinite(grid.values)
    assert finite.any() and not finite.all()
    assert not np.isinf(grid.values).any()
    rows, cols = np.nonzero(finite)
    cx = (cols + 0.5) * grid.h
    cy = (rows + 0.5) * grid.h
    # About half a cell's kernel mass: an isolated cell's support ends near
    # sqrt(2 ln 2) sigma ~= 1.18 sigma.
    assert np.hypot(cx - 100, cy - 100).max() < 1.3 * 20


def test_values_too_large_for_float32_are_refused():
    points = np.array([[100.0, 100.0]])
    with pytest.raises(ValueError, match='float32'):
        hotspot.smooth_map(points, np.array([1e300]), 20, 1000, 1000)


# --- 12. Fraction above cutoff ------------------------------------------------

def test_fraction_above_cutoff_finds_the_80_percent_patch_not_the_50():
    rng = np.random.default_rng(11)
    points = jittered_grid(0, 1000, 0, 600, 8, rng)
    values = np.zeros(len(points))
    in_a = (np.hypot(points[:, 0] - 250, points[:, 1] - 300) < 150)
    in_b = (np.hypot(points[:, 0] - 750, points[:, 1] - 300) < 150)
    values[in_a] = rng.uniform(0, 1, in_a.sum()) < 0.8
    values[in_b] = rng.uniform(0, 1, in_b.sum()) < 0.5
    values = values * 10  # positive cells have value 10, others 0
    grid, _, _, polygons = property_regions(
        points, values, 25, 'Value at least', 0.75,
        statistic='Fraction above cutoff', size=(1000, 600), cutoff=5)
    finite = grid.values[np.isfinite(grid.values)]
    assert finite.min() >= 0 and finite.max() <= 1
    assert len(polygons[0]) == 1
    assert polygons[0][0].contains(Point(250, 300))


# --- 7. Units ------------------------------------------------------------------

def test_radius_converts_micrometres_to_pixels():
    px, unit, um_per_px = hotspot.radius_to_pixels(
        50, {'unit': 'µm', 'value': 0.5})
    assert (px, unit, um_per_px) == (100, 'µm', 0.5)
    px, unit, _ = hotspot.radius_to_pixels(50, {'unit': 'mm', 'value': 0.001})
    assert (px, unit) == (pytest.approx(50), 'µm')
    px, _, _ = hotspot.radius_to_pixels(50, {'unit': 'nm', 'value': 250})
    assert px == pytest.approx(200)


@pytest.mark.parametrize('pixel_size', [
    None, {}, {'unit': 'µm', 'value': 0}, {'unit': 'µm', 'value': None},
    {'unit': 'parsec', 'value': 1}, {'unit': 'µm', 'value': -1},
])
def test_missing_or_bad_scale_means_pixels(pixel_size):
    px, unit, um_per_px = hotspot.radius_to_pixels(50, pixel_size)
    assert (px, unit, um_per_px) == (50, 'px', None)


def test_same_physical_radius_gives_the_same_regions_at_two_pixel_sizes():
    rng = np.random.default_rng(1)
    points, values, _ = two_blob_field(rng)
    results = []
    for um_per_px in (1.0, 0.5):
        scaled = points / um_per_px
        sigma, _, _ = hotspot.radius_to_pixels(
            20, {'unit': 'µm', 'value': um_per_px})
        size = 1000 / um_per_px
        _, _, _, polygons = property_regions(
            scaled, values, sigma, 'Top percent of tissue', 20,
            size=(size, size))
        results.append(sorted(p.area * um_per_px ** 2 for p in polygons[0]))
    for a, b in zip(*results):
        assert a == pytest.approx(b, rel=0.05)


# --- Centroids ---------------------------------------------------------------

def test_polygon_centroids_match_shapely_and_handle_degenerate_rings():
    shapes = [
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [(0, 0), (30, 0), (0, 30), (0, 0)],  # closed ring
        [(5, 5), (5, 5), (5, 5)],  # zero area -> vertex mean
        [(2, 3)],
    ]
    centroids = hotspot.polygon_centroids(shapes)
    assert centroids[0].tolist() == pytest.approx([5, 5])
    triangle = Polygon(shapes[1]).centroid
    assert centroids[1].tolist() == pytest.approx([triangle.x, triangle.y])
    assert centroids[2].tolist() == pytest.approx([5, 5])
    assert centroids[3].tolist() == pytest.approx([2, 3])


def test_proximity_regions_are_clipped_to_the_image():
    seeds = [Point(5, 5), Point(995, 500)]
    regions = hotspot.proximity_regions(seeds, 30, bounds=(0, 0, 1000, 800))
    assert len(regions) == 2
    for region in regions:
        minx, miny, maxx, maxy = region.polygon.bounds
        assert minx >= 0 and miny >= 0 and maxx <= 1000 and maxy <= 800


# --- Review round 1 ------------------------------------------------------------

def test_a_single_selected_grid_cell_keeps_the_cell_at_its_centre():
    # Simplifying a lone square with tolerance h cuts it to a half-area
    # triangle whose diagonal passes through the square's centre.
    h = 10.0
    mask = np.zeros((20, 20), bool)
    mask[5, 7] = True  # x in [70, 80), y in [50, 60)
    ((region,),) = hotspot.masks_to_regions([mask], h)
    (members,) = hotspot.points_in_polygons([region.outline],
                                            np.array([[75.0, 55.0]]))
    assert members.tolist() == [0]
    assert region.polygon.area > 0


def test_a_cell_on_the_edge_between_two_bands_belongs_to_exactly_one():
    h = 10.0
    left = np.zeros((10, 10), bool)
    right = np.zeros((10, 10), bool)
    left[:, :5] = True
    right[:, 5:] = True
    groups = hotspot.masks_to_regions([left, right], h)
    outlines = [r.outline for group in groups for r in group]
    on_edge = np.array([[50.0, 42.0], [20.0, 20.0], [80.0, 80.0]])
    members = hotspot.points_in_polygons(outlines, on_edge)
    assigned = sorted(i for idx in members for i in idx.tolist())
    assert assigned == [0, 1, 2]  # each point once, the edge point included


def test_grid_regions_are_clipped_to_the_image_before_the_area_filter():
    # One 250-px grid cell over a 100 x 100 image.
    mask = np.ones((1, 1), bool)
    ((region,),) = hotspot.masks_to_regions([mask], 250.0,
                                            bounds=(0, 0, 100, 100))
    assert region.outline.bounds == pytest.approx((0, 0, 100, 100))
    assert region.polygon.area <= 100 * 100 + 1e-6
    assert hotspot.masks_to_regions([mask], 250.0, bounds=(0, 0, 100, 100),
                                    min_area_px=20000) == [[]]


def test_a_lone_cell_stays_in_the_support_on_a_coarsened_grid():
    # A 40000-px image caps the grid at about 10 px, far above sigma = 2 px:
    # the continuous peak 0.5/(2 pi s^2) exceeds the discrete kernel's peak.
    points = np.array([[20003.0, 20007.0]])
    grid = hotspot.smooth_map(points, None, 2.0, 40000, 40000,
                              statistic='Density')
    assert grid.support.any()


def test_density_is_edge_corrected_at_the_image_border():
    rng = np.random.default_rng(3)
    points = jittered_grid(0, 1000, 0, 1000, 10, rng)  # uniform, fills image
    grid = hotspot.smooth_map(points, None, 50, 1000, 1000,
                              statistic='Density')
    edge = grid.values[:, 0]
    interior = grid.values[grid.shape[0] // 2, grid.shape[1] // 2]
    assert np.nanmean(edge) == pytest.approx(interior, rel=0.1)


def test_sum_is_edge_corrected_at_the_image_border():
    rng = np.random.default_rng(4)
    points = jittered_grid(0, 1000, 0, 1000, 10, rng)
    grid = hotspot.smooth_map(points, np.full(len(points), 2.0), 50,
                              1000, 1000, statistic='Sum')
    edge = grid.values[0, :]
    interior = grid.values[grid.shape[0] // 2, grid.shape[1] // 2]
    assert np.nanmean(edge) == pytest.approx(interior, rel=0.1)


def test_a_seed_on_the_image_edge_counts_for_its_region():
    regions = hotspot.proximity_regions([Point(0, 50)], 20,
                                        bounds=(0, 0, 100, 100))
    assert len(regions) == 1
    assert regions[0].seed_indices.tolist() == [0]


def test_a_polygon_seed_mostly_outside_the_image_still_counts():
    seed = Polygon([(-30, 40), (5, 40), (5, 60), (-30, 60)])
    regions = hotspot.proximity_regions([seed], 10, bounds=(0, 0, 100, 100))
    assert [r.seed_indices.tolist() for r in regions] == [[0]]


def test_selected_share_reports_ties():
    values = np.zeros((10, 10), np.float32)
    values[:2, :] = 1.0  # 20% at 1, 80% tied at 0
    percentiles = hotspot.pooled_percentiles([values])
    (selection,) = hotspot.select_regions(values, 'Bottom percent of tissue',
                                          20, percentiles)
    assert hotspot.selected_percent([values], [selection.mask]) == \
        pytest.approx(80)


def test_check_threshold_is_the_single_percent_rule():
    assert hotspot.check_threshold('Top percent of tissue', 100) == 100
    for bad in (0, -1, 100.5, float('nan'), 'x', None):
        with pytest.raises(ValueError):
            hotspot.check_threshold('Top percent of tissue', bad)
    assert hotspot.check_threshold('Value at least', -5) == -5
