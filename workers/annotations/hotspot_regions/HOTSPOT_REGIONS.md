# Hotspot Regions

Finds regions of tissue where cells, **on average**, share a quality ("where
are the large cells?", "where is marker X high?"), or that lie within a
distance of cells with a tag ("everything within 100 µm of a bile duct
cell"). It draws one polygon per region and links **every cell inside it,
whatever that cell's own value**, to the region by a connection and/or a tag.
"All cells in the large-cell hotspot" is a different set from "all large
cells"; this tool gives the former. Color by property cannot: it colors each
cell by its own value and never groups neighbors into a region.

Property mode can also save the smoothed map, which NimbusImage's **Map
Layers** palette shows as a heat map with a live threshold preview, so the
radius and threshold can be chosen by eye before regions are created.

Spec: NimbusImage `codebaseDocumentation/HOTSPOT_REGIONS_WORKER.md` (Part A;
the map file contract is §5.8) and `SCALAR_MAP_LAYER.md` (the layer that reads
the map).

## How It Works

The cells are the points and polygons carrying any of **Cell tags**; a
polygon counts at its area centroid. Each location (XY, Z, Time) is processed
on its own: positions are never mixed.

### Property hotspot

A smoothing of the method's first step in *Informed spatially aware patterns
for multiplexed immunofluorescence data* (ISPat, Sci Rep 2026), generalized
from the density of one cell type to any per-cell metric:

1. **Grid.** Cell size `h = σ / 4` pixels, coarsened so the image's long side
   is at most 4096 cells. It covers the whole image, so polygons line up with
   it.
2. **Bin and smooth.** Per grid cell, the cell count `W` and the value sum `S`;
   both are smoothed with a Gaussian of `σ = Radius`.
3. **Statistic.**
   - `Mean`: `Ŝ / Ŵ`, the kernel-weighted mean of the neighbors' values. The
     ratio cancels edge effects (tissue borders do not look "low").
   - `Fraction above cutoff`: `Mean` of `1 if value ≥ Cutoff else 0`, the
     share of positive cells nearby (0 to 1).
   - `Sum`: `Ŝ` per µm² (total value per area).
   - `Density`: `Ŵ` per µm² (cells per area; Property is not used).
4. **Support (tissue) mask.** Only grid cells with at least about half a
   cell's kernel mass nearby are tissue (an isolated cell's support ends near
   1.2σ). Outside it the map is undefined: empty background is never a
   "low-density hotspot", and a mean never divides by almost zero.
5. **Threshold.** Percent thresholds are shares of **tissue area** (support
   cells only), from the 0th–100th percentiles of the map pooled over all
   locations: `Top percent N` cuts at `percentiles[100 - N]`, `Bottom percent
   N` at `percentiles[N]`, exactly what the Map Layers palette previews.
   Comparisons are inclusive (`≥`, `≤`) and made against the saved float32
   values. `Quantile bands (5)` splits the tissue into fifths, `band 1` the
   highest (the paper's "Area 1").
6. **Polygons.** Each 4-connected region of the thresholded grid is traced
   along its grid cells' edges (`rasterio.features.shapes`); all of a
   location's outlines are then simplified together
   (`shapely.coverage_simplify`, tolerance `h`), which keeps shared edges
   shared, so neighboring regions (adjacent bands, two hotspots one grid cell
   apart) never overlap and no cell is a member of two.

The bandwidth is chosen by the user, not by cross-validation: a radius in µm
is easier to reason about and to iterate on.

### Proximity to tag

The seeds are the cells carrying any of **Seed tags** (a polygon seed is
buffered by its outline, a point by its position). Each seed is buffered by
the radius, the buffers are unioned and clipped to the image, and each
connected part is one region.
Regions with fewer than **Min seed cells per region** seeds are dropped. No
grid is involved, so these polygons are exact. The seed cells themselves are
members.

Setting **Seed tags** to the same tags as **Cell tags** finds **colonies**:
every group of cells chained together within the radius becomes one region
(organoids, colonies).

### Membership

A cell is a member of a region when its centroid lies inside the region's
polygon, **holes included**: a cell in a hole is not a member. Every cell in
Cell tags at that location is eligible, not only the cells above the
threshold. That is the point of the tool.

## Interface Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| **Hotspot regions** | notes | | Description and docs link. |
| **Mode** | select | `Property hotspot` | `Property hotspot` or `Proximity to tag`. |
| **Cell tags** | tags | (required) | The cells to analyze: smoothed over, and the candidates for membership. Any of the tags. |
| **Property** | text | `""` | Property mode. `Property name` or `Property name/sub/key` for nested values (e.g. `Blob metrics/Area`), matched by name, case-insensitively, against the dataset's configurations. Required except for `Density`. |
| **Statistic** | select | `Mean` | `Mean`, `Fraction above cutoff`, `Sum`, `Density`. |
| **Cutoff** | number | 0 | `Fraction above cutoff` only: a cell is positive when its value is at least this. |
| **Seed tags** | tags | | Proximity mode (required there): the cells regions grow from. |
| **Radius (µm)** | number | 50 | Property mode: the Gaussian's σ. Proximity mode: the distance from a seed. Pixels when the dataset has no pixel size. |
| **Threshold type** | select | `Top percent of tissue` | Property mode: `Top percent of tissue`, `Bottom percent of tissue`, `Value at least`, `Value at most`, `Quantile bands (5)`. |
| **Threshold** | number | 20 | A percent (above 0, at most 100) for the percent types; a map value for the value types; ignored for bands. |
| **Min seed cells per region** | number | 1 | Proximity mode: drop regions with fewer seeds (suppresses isolated single seeds). |
| **Min region area (µm²)** | number | 0 | Drop smaller regions (pixels² without a pixel size). |
| **Connect members to region** | checkbox | on | Connect each region (parent) to every member (child). |
| **Tag members** | text | `""` | Add this tag to every member. Empty: no tag. See Re-running. |
| **Save map layer** | checkbox | on | Property mode: save the smoothed map for the Map Layers palette. |
| **Create regions** | checkbox | on | Off: save the map only, to choose a threshold in the palette before making any polygons. |
| **Replace previous run** | checkbox | on | Delete what this tool made last time before writing the new result. |

The tool's own tags (set when the tool is created) go on every region and
connection.

## Outputs

1. **Region polygons**, one per region, at the region's XY/Z/Time and the
   tool's channel, tagged with:
   - the tool's tags;
   - a descriptive tag naming the run, with the unit actually used, e.g.
     `hotspot: Blob metrics/Area mean top 20% (50 µm)`,
     `hotspot: density quantile bands (30 µm)`, or
     `within 100 µm of bile duct`;
   - `band 1` … `band 5` for quantile bands;
   - `hotspot-run:<tool id>`, which marks the tool's own regions for re-runs;
   - `hotspot-members:<tag>` when Tag members is set, recording which tag the
     run gave its members.
2. **Connections** region (parent) → member cell (child), tagged with the
   tool's tags, the descriptive tag and the band.
3. **Member tag** appended to every member's tags (one bulk
   `PUT upenn_annotation/multiple` per 5,000 cells).
4. **Saved map** (property mode, Save map layer on): an item
   `hotspot_map_<tool id>.npz` in the dataset folder, described by its
   `nimbusScalarMap` metadata (below).

Because the outputs are ordinary annotations, tags and connections, every
Nimbus feature applies with no extra work: filters, Selection Summary,
connection-based properties such as children count, blob property workers run
on the regions, and CSV/JSON export.

### The saved map (contract with the Map Layers palette)

- One `.npz` (`numpy.savez_compressed`) holding one **float32** 2-D array per
  location, keyed `xy{XY}_z{Z}_t{Time}`. Cells outside the support mask are
  `NaN`; every other cell is finite (never `±inf`; a property so large that
  its smoothed values overflow float32 fails the job).
- `array[row, col]` covers image pixels `x ∈ [col·h, (col+1)·h)`,
  `y ∈ [row·h, (row+1)·h)`, with `h = gridSpacingPx` and `originPx = [0, 0]`.
- Item metadata `nimbusScalarMap`:

  | Key | Value |
  |---|---|
  | `version` | `1` |
  | `toolId` | the tool's id, never empty (the palette matches a re-run's map to the one it replaces by it) |
  | `name` | e.g. `Blob metrics/Area mean, 50 µm`, `Cell density density, 30 µm` |
  | `property` | the resolved property path, or `null` for `Density` |
  | `statistic`, `cutoff` | the statistic; the cutoff for `Fraction above cutoff`, else `null` |
  | `cellTags`, `radius`, `radiusUnit` | as run; `radiusUnit` is `µm`, or `px` without a pixel size |
  | `gridSpacingPx`, `originPx`, `shape` | the geometry above; `shape` is `[rows, cols]` |
  | `locations` | `[{XY, Z, Time, key}]`, one per array |
  | `valueRange` | `[min, max]` of the saved float32 values |
  | `percentiles` | 101 values, the 0th–100th percentiles of the saved float32 values pooled over locations, non-decreasing |
  | `units` | `cells/µm²` (Density), `per µm²` (Sum), `fraction`, or `""` (Mean: the property's own unit, which the worker does not know); `px²` instead of `µm²` without a pixel size |

- The `.npz` is not a large image, so the dataset does not pick it up as a
  source of image data.
- Proximity mode saves no map: its regions are exact and there is nothing to
  threshold.

## Re-running

Re-running with new settings does not pile up stale regions. With **Replace
previous run** on:

- When **Create regions** is on, the polygons carrying this tool's
  `hotspot-run:<tool id>` tag are deleted first (the server deletes their
  connections with them), and the member tag the previous run recorded
  (`hotspot-members:<tag>`) is removed **from every object that carries it**.
  Only that run tag selects what is deleted, never the tool's or the user's
  own tags, so the user's annotations are never deleted.
- When a map is saved, this tool's previous map item (matched on
  `nimbusScalarMap.toolId`) is deleted first.

**The member tag belongs to the tool.** Choose a tag name you do not use for
anything else: a re-run removes the previous run's member tag from every
object in the dataset that carries it, including objects you tagged by hand
with the same name.

With **Create regions** off, the previous regions are kept (you are looking at
the map before deciding); with **Save map layer** off, the previous map is
kept.

All computing (cells, property values, map, regions) happens before anything
is deleted, so a run that fails, e.g. on an unknown property, leaves the
previous run in place.

## Implementation Details

- **Cells.** `GET upenn_annotation` filters tags with "all of", so the worker
  asks once per Cell/Seed tag and shape (point, polygon) and merges, for
  "any of". No `limit` is passed, so the client pages through the dataset.
- **Properties.** There is no property-picker interface type yet, so Property
  is text. The dataset's configurations come from the job's `configurationId`
  when present, otherwise from the dataset's views (annotation-worker jobs do
  not carry it). Their properties are loaded in one
  `POST annotation_property/batch`; values for just the chosen path come from
  `POST annotation_property_values/batch` in chunks of 50,000 cells, never by
  paging every property value of the dataset. Unknown and ambiguous names are
  errors that list the available property names; a path that stops at a
  nested group (e.g. `Blob intensity` without a channel) is an error that lists
  its sub-keys. Cells with a missing or non-finite value are left out of the
  map with a warning, and can still be members.
- **Units.** The radius is converted with `params['scales']['pixelSize']`
  (`annotation_utilities.units.convert_units`; `um` and `μm` are accepted as
  `µm`). A missing, zero or unknown pixel size gives a warning and the radius
  is read as pixels; the unit used is in the descriptive tag and the map
  metadata, so a result is never silently in the wrong unit.
- **Coordinates.** Everything is computed in annotation space (image pixels,
  origin at the top-left corner), so no 0.5-pixel shift or x/y swap applies.
- **Holes.** Nimbus polygons are a single ring, so a region is drawn by its
  exterior only, while membership uses the full polygon. **The drawn blob can
  cover a hole whose cells are not connected or tagged.**
- **Limits.** A run that would create more than 50,000 regions fails before
  writing anything: the radius is then almost always far below the spacing
  between cells and the map is noise.
- **Errors.** Invalid settings (an empty or null `select`, Cell tags that are
  not a list, a non-positive radius, a percent outside (0, 100], a missing
  property, a job without a tool id) are reported with `sendError` and the job
  is then failed (raised), so it is recorded as ERROR, not SUCCESS.
- **Performance** (one location, local benchmark): 700,000 cells, σ = 100 px
  on a 40,000-px image, smoothing 0.1 s, top-20% regions and membership
  0.8 s, five quantile bands 2.8 s; proximity with 100,000 seeds 7 s. The
  4096² worst-case grid smooths in 0.6 s.

## Notes

- CPU only (`isGPUWorker="false"`); base image `nimbusimage/worker-base`, plus
  `rasterio` for tracing outlines.
- Out of scope (spec §9): creating regions from the Map Layers palette,
  region math (AND/OR/NOT of regions), combining several metrics, a per-cell
  neighborhood-score property, automatic bandwidth, 3-D smoothing.
- Related: **Connect to Nearest** (connections by distance), the **Map Layers**
  palette in NimbusImage.

## Build and Test

```bash
./build_workers.sh hotspot_regions
./build_workers.sh --build-and-run-tests hotspot_regions
```

The tests mock `annotation_client` and run against an in-memory fake of the
server (`tests/test_entrypoint.py`); the map, threshold, polygon and
membership code is tested directly (`tests/test_hotspot.py`).
