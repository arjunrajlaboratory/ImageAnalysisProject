"""Hotspot Regions: region polygons where cells share a quality, or near a tag.

Spec: NimbusImage codebaseDocumentation/HOTSPOT_REGIONS_WORKER.md (Part A).
Two modes:

- **Property hotspot**: smooth a per-cell property (or plain cell density)
  over the tissue, threshold the smoothed map and draw a polygon around each
  hotspot. Optionally saves the map for NimbusImage's scalar map layer.
- **Proximity to tag**: a polygon around everything within a radius of cells
  carrying a seed tag, one per connected cluster.

Every cell inside a region becomes a member, whatever its own value: members
are connected to the region and/or tagged. The math lives in ``hotspot.py``;
this file reads settings, talks to the server and writes the outputs.
"""
import argparse
import json
import math
import os
import re
import sys
import tempfile
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field

import annotation_client.annotations as annotations
import annotation_client.tiles as tiles
import annotation_client.workers as workers
from annotation_client.utils import sendError, sendProgress, sendWarning
from girder_client import HttpError

import annotation_utilities.annotation_tools as annotation_tools

import hotspot

RUN_TAG_PREFIX = 'hotspot-run:'
MEMBER_TAG_PREFIX = 'hotspot-members:'
VALUE_BATCH_SIZE = 50000
CONNECTION_BATCH_SIZE = 10000
TAG_UPDATE_BATCH_SIZE = 5000
DELETE_BATCH_SIZE = 10000
# A percent selection that ties make differ from the request by more than
# this many points of tissue gets a warning (as the map panel shows it).
TIE_WARNING_POINTS = 5.0
# A run that would write more regions than this is almost always a radius far
# below the spacing between cells (the map is noise); refuse it before writing.
MAX_REGIONS = 50000
MAP_VERSION = 1

DOCS_URL = ('https://github.com/arjunrajlaboratory/ImageAnalysisProject/'
            'blob/master/workers/annotations/hotspot_regions/HOTSPOT_REGIONS.md')


def interface(image, apiUrl, token):
    client = workers.UPennContrastWorkerPreviewClient(
        apiUrl=apiUrl, token=token)
    interface = {
        'Hotspot regions': {
            'type': 'notes',
            'value': (
                'Finds regions of tissue where cells, on average, share a '
                'quality (a smoothed property, or cell density), or that lie '
                'within a distance of cells with a tag. Draws one polygon per '
                'region and links every cell inside it, whatever its own '
                'value, by a connection and/or a tag. Property mode can also '
                'save the smoothed map, shown by the Map Layers palette. '
                f'<a href="{DOCS_URL}" target="_blank">Learn more</a>'),
            'displayOrder': 0,
        },
        'Mode': {
            'type': 'select',
            'items': hotspot.MODES,
            'default': 'Property hotspot',
            'tooltip': ('Property hotspot: threshold a smoothed per-cell '
                        'statistic.\nProximity to tag: everything within the '
                        'radius of cells with a seed tag.'),
            'displayOrder': 1,
        },
        'Cell tags': {
            'type': 'tags',
            'required': True,
            'tooltip': ('The cells to analyze (points or polygons with any of '
                        'these tags). They are smoothed over and are the '
                        'candidates for membership.'),
            'displayOrder': 2,
        },
        'Property': {
            'type': 'text',
            'default': '',
            'tooltip': ('Property mode. A property name, or name/sub/key for '
                        'nested values, e.g. "Blob metrics/Area". Not used by '
                        'the Density statistic.'),
            'vueAttrs': {'placeholder': 'e.g. Blob metrics/Area',
                         'persistentPlaceholder': True},
            'displayOrder': 3,
        },
        'Statistic': {
            'type': 'select',
            'items': hotspot.STATISTICS,
            'default': 'Mean',
            'tooltip': ('Property mode.\nMean: are cells here large on '
                        'average?\nFraction above cutoff: what share of cells '
                        'here have a value of at least Cutoff?\nSum: total per '
                        'area.\nDensity: cells per area (ignores Property).'),
            'displayOrder': 4,
        },
        'Cutoff': {
            'type': 'number',
            'min': -1e12,
            'max': 1e12,
            'default': 0,
            'tooltip': ('Fraction above cutoff only: a cell counts as positive '
                        'when its value is at least this. The map is then a '
                        'fraction from 0 to 1.'),
            'displayOrder': 5,
        },
        'Seed tags': {
            'type': 'tags',
            'tooltip': ('Proximity mode (required there): the cells regions '
                        'grow from, e.g. bile duct cells. Use the same tags as '
                        'Cell tags to find colonies.'),
            'displayOrder': 6,
        },
        'Radius (µm)': {
            'type': 'number',
            'min': 0,
            'max': 100000,
            'default': 50,
            'unit': 'µm',
            'tooltip': ('Property mode: the smoothing kernel\'s sigma.\n'
                        'Proximity mode: the distance from a seed cell.\n'
                        'Read as pixels when the dataset has no pixel size.'),
            'displayOrder': 7,
        },
        'Threshold type': {
            'type': 'select',
            'items': hotspot.THRESHOLD_TYPES,
            'default': 'Top percent of tissue',
            'tooltip': ('Property mode. Percent types use the share of tissue '
                        'area, pooled over every XY/Z/Time; value types use '
                        'the map\'s value; quantile bands split the tissue '
                        'into fifths (band 1 highest). Tied values can make '
                        'the share differ (a warning says so).'),
            'displayOrder': 8,
        },
        'Threshold': {
            'type': 'number',
            'min': -1e12,
            'max': 1e12,
            'default': 20,
            'tooltip': ('A percent for the percent types, a value for the '
                        'value types; ignored for quantile bands.'),
            'displayOrder': 9,
        },
        'Min seed cells per region': {
            'type': 'number',
            'min': 1,
            'max': 1000000,
            'default': 1,
            'tooltip': 'Proximity mode: drop regions with fewer seed cells.',
            'displayOrder': 10,
        },
        'Min region area (µm²)': {
            'type': 'number',
            'min': 0,
            'max': 1e12,
            'default': 0,
            'unit': 'µm²',
            'tooltip': 'Drop smaller regions (pixels² without a pixel size).',
            'displayOrder': 11,
        },
        'Connect members to region': {
            'type': 'checkbox',
            'default': True,
            'tooltip': 'Connect each region (parent) to every member cell.',
            'displayOrder': 12,
        },
        'Tag members': {
            'type': 'text',
            'default': '',
            'tooltip': ('Add this tag to every member cell. Empty: no tag. '
                        'The tag belongs to this tool: a re-run with Replace '
                        'previous run and Create regions on removes the '
                        'previous run\'s member tag from every point and '
                        'polygon carrying it, even ones tagged by hand.'),
            'displayOrder': 13,
        },
        'Save map layer': {
            'type': 'checkbox',
            'default': True,
            'tooltip': ('Property mode: save the smoothed map, to view it in '
                        'the Map Layers palette.'),
            'displayOrder': 14,
        },
        'Create regions': {
            'type': 'checkbox',
            'default': True,
            'tooltip': ('Property mode, off: save the map only, to choose a '
                        'threshold in the Map Layers palette before making '
                        'regions. Proximity mode needs it on.'),
            'displayOrder': 15,
        },
        'Replace previous run': {
            'type': 'checkbox',
            'default': True,
            'tooltip': ('Delete the regions (and saved map) this tool made '
                        'before, instead of adding to them.'),
            'displayOrder': 16,
        },
    }
    client.setWorkerImageInterface(image, interface)


# --- Settings ----------------------------------------------------------------

@dataclass
class Settings:
    mode: str
    cell_tags: list
    property_path: str
    statistic: str
    cutoff: float
    seed_tags: list
    radius: float
    threshold_type: str
    threshold: object
    min_seeds: int
    min_area: float
    connect: bool
    member_tag: str
    save_map: bool
    create_regions: bool
    replace: bool
    tool_id: str
    output_tags: list = field(default_factory=list)
    channel: int = 0

    @property
    def property_mode(self):
        return self.mode == 'Property hotspot'

    @property
    def needs_values(self):
        return self.property_mode and self.statistic != 'Density'

    @property
    def run_tag(self):
        return RUN_TAG_PREFIX + self.tool_id


def _tag_list(value, name, required):
    if value is None or value == '' or value == []:
        if required:
            raise ValueError(f"'{name}' is required: select at least one tag.")
        return []
    if not isinstance(value, list) or not all(
            isinstance(tag, str) for tag in value):
        raise ValueError(
            f"'{name}' has an unexpected format ({type(value).__name__}: "
            f"{value!r}); expected a list of tags. Re-select the tags and save "
            f"the tool again.")
    tags = list(OrderedDict.fromkeys(t for t in value if t.strip()))
    if required and not tags:
        raise ValueError(f"'{name}' is required: select at least one tag.")
    return tags


def _number(value, name, minimum=None, above=None):
    if isinstance(value, bool) or value is None or value == '':
        raise ValueError(f"'{name}' must be a number, got {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a number, got {value!r}.")
    if not math.isfinite(number):
        raise ValueError(f"'{name}' must be a finite number, got {value!r}.")
    if minimum is not None and number < minimum:
        raise ValueError(f"'{name}' must be at least {minimum:g}, got {value!r}.")
    if above is not None and number <= above:
        raise ValueError(f"'{name}' must be above {above:g}, got {value!r}.")
    return number


def _checkbox(workerInterface, name, default):
    value = workerInterface.get(name, default)
    return default if value is None else bool(value)


def parse_settings(workerInterface, params):
    """Validate the tool settings; raises ``ValueError`` with a message for
    the user. Only the fields the chosen mode uses are required."""
    wi = workerInterface or {}
    mode = annotation_tools.get_required_select(
        wi.get('Mode'), 'Mode', hotspot.MODES)
    cell_tags = _tag_list(wi.get('Cell tags'), 'Cell tags', required=True)
    radius = _number(wi.get('Radius (µm)'), 'Radius (µm)', above=0)
    min_area = _number(wi.get('Min region area (µm²)', 0),
                       'Min region area (µm²)', minimum=0)
    min_seeds = _number(wi.get('Min seed cells per region', 1),
                        'Min seed cells per region', minimum=1)

    statistic, threshold_type, threshold = 'Mean', None, None
    cutoff, seed_tags = 0.0, []
    property_path = str(wi.get('Property') or '').strip()
    if mode == 'Property hotspot':
        statistic = annotation_tools.get_required_select(
            wi.get('Statistic'), 'Statistic', hotspot.STATISTICS)
        threshold_type = annotation_tools.get_required_select(
            wi.get('Threshold type'), 'Threshold type', hotspot.THRESHOLD_TYPES)
        if threshold_type != 'Quantile bands (5)':
            threshold = _number(wi.get('Threshold'), 'Threshold')
            try:
                hotspot.check_threshold(threshold_type, threshold)
            except ValueError as exc:
                raise ValueError(f"'Threshold': {exc}.") from exc
        if statistic == 'Fraction above cutoff':
            cutoff = _number(wi.get('Cutoff', 0), 'Cutoff')
        if statistic != 'Density' and not property_path:
            raise ValueError(
                f"The {statistic!r} statistic needs a 'Property' (e.g. "
                f"'Blob metrics/Area'). Choose 'Density' to map plain cell "
                f"density.")
    else:
        seed_tags = _tag_list(wi.get('Seed tags'), 'Seed tags', required=True)

    tool_id = params.get('id')
    if not isinstance(tool_id, str) or not tool_id.strip():
        raise ValueError(
            'The job has no tool id, which marks this tool\'s regions and map '
            'for re-runs. Run the tool from NimbusImage.')

    create_regions = _checkbox(wi, 'Create regions', True)
    save_map = _checkbox(wi, 'Save map layer', True)
    if not create_regions and (mode != 'Property hotspot' or not save_map):
        raise ValueError(
            "These settings write nothing: turn on 'Create regions'"
            + (" or 'Save map layer'." if mode == 'Property hotspot' else
               " (Proximity mode saves no map)."))

    output_tags = params.get('tags') or []
    if not isinstance(output_tags, list):
        output_tags = []
    channel = params.get('channel')
    return Settings(
        mode=mode, cell_tags=cell_tags, property_path=property_path,
        statistic=statistic, cutoff=cutoff, seed_tags=seed_tags,
        radius=radius, threshold_type=threshold_type, threshold=threshold,
        min_seeds=int(math.ceil(min_seeds)), min_area=min_area,
        connect=_checkbox(wi, 'Connect members to region', True),
        member_tag=str(wi.get('Tag members') or '').strip(),
        save_map=save_map,
        create_regions=create_regions,
        replace=_checkbox(wi, 'Replace previous run', True),
        tool_id=tool_id.strip(),
        output_tags=[t for t in output_tags if isinstance(t, str)],
        channel=channel if isinstance(channel, int) else 0,
    )


# --- Properties ----------------------------------------------------------------

def resolve_property(text, properties):
    """Match ``'Name'`` or ``'Name/sub/key'`` to a property, by name,
    case-insensitively. Returns ``(property, subkeys)``.

    The longest leading run of segments that names a property wins, so a
    property whose own name contains ``/`` still resolves.
    """
    parts = [part.strip() for part in str(text).split('/')]
    names = sorted({str(p.get('name', '')).strip() for p in properties})
    for end in range(len(parts), 0, -1):
        name = '/'.join(parts[:end]).lower()
        matches = [p for p in properties
                   if str(p.get('name', '')).strip().lower() == name]
        if len(matches) > 1:
            raise ValueError(
                f"There is more than one property named "
                f"{'/'.join(parts[:end])!r}; rename one of them so the "
                f"'Property' field is unambiguous.")
        if matches:
            return matches[0], [k for k in parts[end:] if k]
    available = ', '.join(repr(n) for n in names) or 'none'
    raise ValueError(
        f"No property named {parts[0]!r} in this dataset's configurations. "
        f"Available properties: {available}.")


def value_at_path(values, property_id, subkeys, label=None):
    """The value at ``values[property_id][subkey]...``, or ``None`` when
    missing. Raises ``ValueError`` (listing the sub-keys) when the path stops
    at a nested object instead of a number; ``label`` names the property in
    that message (its id otherwise)."""
    node = values.get(property_id) if isinstance(values, dict) else None
    for key in subkeys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    if isinstance(node, dict):
        keys = ', '.join(repr(k) for k in sorted(node))
        path = '/'.join([label or property_id] + list(subkeys))
        raise ValueError(
            f"The property path stops at a group of values ({path}); add one "
            f"of its sub-keys to 'Property': {keys}.")
    return node


def sub_key_hint(annotationClient, datasetId, annotation_ids, property_id,
                 subkeys, label):
    """Why no cell has a value at a property path: the keys that exist where
    the path stops matching, read from a sample of the cells."""
    gc = annotationClient.client
    documents = gc.post('annotation_property_values/batch', json={
        'datasetId': datasetId, 'annotationIds': annotation_ids[:500],
        'propertyPaths': [[property_id]]}) or []
    keys, depth = set(), 0
    for document in documents:
        node = (document.get('values') or {}).get(property_id)
        level = 0
        for key in subkeys:
            if not isinstance(node, dict) or key not in node:
                break
            node, level = node[key], level + 1
        if isinstance(node, dict):
            if level > depth:
                keys, depth = set(), level
            if level == depth:
                keys.update(node)
    path = '/'.join([label] + list(subkeys))
    if not documents:
        return (f"No cell has a value for {label!r}: compute that property "
                f"for these cells first.")
    if keys:
        prefix = '/'.join([label] + list(subkeys[:depth]))
        listed = ', '.join(repr(k) for k in sorted(keys))
        return (f"No cell has a number at {path!r}. The keys under "
                f"{prefix!r} are: {listed}.")
    return f"No cell has a number at {path!r}."


def _as_finite(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_properties(annotationClient, datasetId, params):
    """Every property of the dataset's configurations, in one batch call."""
    gc = annotationClient.client
    if params.get('configurationId'):
        configuration_ids = [params['configurationId']]
    else:
        # Annotation-worker jobs do not carry the configuration; a dataset's
        # views name every configuration it is used in.
        views = annotationClient.getDatasetViewsByDatasetId(datasetId) or []
        configuration_ids = list(OrderedDict.fromkeys(
            v['configurationId'] for v in views if v.get('configurationId')))
    property_ids = []
    for configuration_id in configuration_ids:
        try:
            configuration = gc.get(f'upenn_collection/{configuration_id}')
        except HttpError:
            continue  # a view can outlive its deleted configuration
        property_ids.extend(
            (configuration.get('meta') or {}).get('propertyIds') or [])
    property_ids = list(OrderedDict.fromkeys(property_ids))
    if not property_ids:
        return []
    return gc.post('annotation_property/batch', json={'ids': property_ids})


def fetch_values(annotationClient, datasetId, annotation_ids, property_id,
                 subkeys, label=None):
    """``{annotationId: raw value}`` for one property path, in chunks."""
    gc = annotationClient.client
    out = {}
    path = [property_id] + list(subkeys)
    for start in range(0, len(annotation_ids), VALUE_BATCH_SIZE):
        chunk = annotation_ids[start:start + VALUE_BATCH_SIZE]
        documents = gc.post('annotation_property_values/batch', json={
            'datasetId': datasetId, 'annotationIds': chunk,
            'propertyPaths': [path]})
        for document in documents or []:
            out[document['annotationId']] = value_at_path(
                document.get('values') or {}, property_id, subkeys, label)
    return out


# --- Cells -----------------------------------------------------------------------

def tag_query(tags):
    """The ``tags`` query value: JSON, URL-encoded. The client pastes it into
    the URL as is, so a tag with ``+``, ``&``, ``#`` or ``%`` would otherwise
    reach the server altered or cut off."""
    return urllib.parse.quote(json.dumps(tags), safe='')


def load_tagged(annotationClient, datasetId, tags):
    """Points and polygons carrying ANY of ``tags``.

    The server's tag filter requires all of the given tags, so ask once per
    tag and merge. No ``limit``: the client pages through the whole dataset.
    """
    found = OrderedDict()
    for tag in tags:
        for shape in ('point', 'polygon'):
            for annotation in annotationClient.getAnnotationsByDatasetId(
                    datasetId, shape=shape, tags=tag_query([tag])) or []:
                found.setdefault(annotation['_id'], annotation)
    return annotation_tools.get_annotations_with_tags(
        list(found.values()), tags, exclusive=False)


def location_key(annotation):
    location = annotation.get('location') or {}
    return (int(location.get('XY', 0)), int(location.get('Z', 0)),
            int(location.get('Time', 0)))


def map_key(location):
    return f'xy{location[0]}_z{location[1]}_t{location[2]}'


def centroids(annotation_list):
    """``(N, 2)`` centroids; a point is itself, a polygon its area centroid."""
    import numpy as np

    out = np.zeros((len(annotation_list), 2))
    polygon_rows, polygon_coords = [], []
    for i, annotation in enumerate(annotation_list):
        coords = annotation['coordinates']
        if annotation['shape'] == 'point' or len(coords) < 3:
            out[i] = [coords[0]['x'], coords[0]['y']]
        else:
            polygon_rows.append(i)
            polygon_coords.append([(c['x'], c['y']) for c in coords])
    if polygon_rows:
        out[polygon_rows] = hotspot.polygon_centroids(polygon_coords)
    return out


def seed_geometry(annotation):
    from shapely import make_valid
    from shapely.geometry import Point, Polygon

    coords = [(c['x'], c['y']) for c in annotation['coordinates']]
    if annotation['shape'] == 'polygon' and len(coords) >= 3:
        geometry = make_valid(Polygon(coords))
        if not geometry.is_empty and geometry.area > 0:
            return geometry
        centre = hotspot.polygon_centroids([coords])[0]
        return Point(centre)
    return Point(coords[0])


def usable(annotation_list, run_tag):
    """Objects with coordinates, leaving out this tool's own earlier regions
    (their output tags may include a cell or seed tag)."""
    return [a for a in annotation_list
            if a.get('coordinates') and run_tag not in (a.get('tags') or [])]


# --- Labels ------------------------------------------------------------------------

def _fmt(number):
    return f'{number:g}'


def describe(settings, unit, property_label):
    """The automatic descriptive tag on every region."""
    if not settings.property_mode:
        return (f'within {_fmt(settings.radius)} {unit} of '
                f'{" / ".join(settings.seed_tags)}')
    if settings.statistic == 'Density':
        statistic = 'density'
    elif settings.statistic == 'Fraction above cutoff':
        statistic = f'{property_label} fraction ≥ {_fmt(settings.cutoff)}'
    else:
        statistic = f'{property_label} {settings.statistic.lower()}'
    threshold = {
        'Top percent of tissue': lambda t: f'top {_fmt(t)}%',
        'Bottom percent of tissue': lambda t: f'bottom {_fmt(t)}%',
        'Value at least': lambda t: f'at least {_fmt(t)}',
        'Value at most': lambda t: f'at most {_fmt(t)}',
        'Quantile bands (5)': lambda t: 'quantile bands',
    }[settings.threshold_type](settings.threshold)
    return f'hotspot: {statistic} {threshold} ({_fmt(settings.radius)} {unit})'


def map_units(statistic, unit):
    area = 'µm²' if unit == 'µm' else 'px²'
    return {'Density': f'cells/{area}', 'Sum': f'per {area}',
            'Fraction above cutoff': 'fraction', 'Mean': ''}[statistic]


def _unique(items):
    return list(OrderedDict.fromkeys(items))


# --- Writes --------------------------------------------------------------------------

def _chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def previous_regions(annotationClient, datasetId, run_tag):
    """This tool's earlier region polygons: exactly the run tag, nothing else."""
    found = annotationClient.getAnnotationsByDatasetId(
        datasetId, shape='polygon', tags=tag_query([run_tag])) or []
    return [a for a in found if run_tag in (a.get('tags') or [])]


def delete_previous_maps(gc, datasetId, tool_id, keep):
    """Delete this tool's maps except ``keep`` (the one just uploaded)."""
    for item in list(gc.listItem(datasetId)):
        meta = (item.get('meta') or {}).get('nimbusScalarMap')
        if (isinstance(meta, dict) and meta.get('toolId') == tool_id
                and item['_id'] != keep):
            gc.delete(f'item/{item["_id"]}')


def update_member_tags(annotationClient, datasetId, strip_tags, member_tag,
                       member_ids, known, skip_ids):
    """Remove the previous run's member tags and add this run's, in bulk.

    ``known`` maps id -> annotation for the cells already loaded; objects
    carrying a stripped tag are loaded here. Only changed objects are sent.
    """
    gc = annotationClient.client
    current = {}
    for tag in strip_tags:
        for annotation in load_tagged(annotationClient, datasetId, [tag]):
            if annotation['_id'] not in skip_ids:
                current.setdefault(annotation['_id'],
                                   list(annotation.get('tags') or []))
    original = {k: list(v) for k, v in current.items()}
    for annotation_id in current:
        current[annotation_id] = [t for t in current[annotation_id]
                                  if t not in strip_tags]
    if member_tag:
        for annotation_id in member_ids:
            if annotation_id not in current:
                tags = list(known[annotation_id].get('tags') or [])
                original[annotation_id] = list(tags)
                current[annotation_id] = tags
            if member_tag not in current[annotation_id]:
                current[annotation_id].append(member_tag)
    updates = [{'_id': k, 'tags': v} for k, v in current.items()
               if v != original[k]]
    for chunk in _chunks(updates, TAG_UPDATE_BATCH_SIZE):
        gc.put('upenn_annotation/multiple', json=chunk)
    return len(updates)


def upload_map(gc, datasetId, settings, grids, meta):
    import numpy as np

    safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', settings.tool_id)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, f'hotspot_map_{safe_id}.npz')
        np.savez_compressed(path, **{
            map_key(location): grid.values for location, grid in grids.items()})
        uploaded = gc.uploadFileToFolder(datasetId, path,
                                         mimeType='application/octet-stream')
    gc.addMetadataToItem(uploaded['itemId'], {'nimbusScalarMap': meta})
    return uploaded['itemId']


# --- Compute ---------------------------------------------------------------------------

def _fail(message, exc):
    sendError(message, info=str(exc))
    raise exc


def compute(datasetId, apiUrl, token, params):
    """See the module docstring and HOTSPOT_REGIONS.md.

    Everything is computed before anything is written, and the new regions
    and map are written before the previous run's are deleted, so a run that
    fails (an unknown property, no cells, a failed upload) leaves the
    previous run in place.
    """
    import numpy as np

    try:
        settings = parse_settings(params.get('workerInterface'), params)
    except ValueError as exc:
        _fail('Invalid Hotspot Regions settings', exc)

    annotationClient = annotations.UPennContrastAnnotationClient(
        apiUrl=apiUrl, token=token)
    gc = annotationClient.client
    tileClient = tiles.UPennContrastDataset(
        apiUrl=apiUrl, token=token, datasetId=datasetId)
    size_x = float(tileClient.tiles['sizeX'])
    size_y = float(tileClient.tiles['sizeY'])
    bounds = (0.0, 0.0, size_x, size_y)

    pixel_size = ((params.get('scales') or {}).get('pixelSize'))
    radius_px, unit, um_per_px = hotspot.radius_to_pixels(
        settings.radius, pixel_size)
    if um_per_px is None:
        sendWarning('No pixel size: radius read as pixels',
                    info=f'The dataset has no usable pixel size '
                         f'({pixel_size!r}), so Radius is '
                         f'{_fmt(settings.radius)} pixels and areas are in '
                         f'pixels².')
    pixel_area = um_per_px ** 2 if um_per_px else 1.0
    min_area_px = settings.min_area / pixel_area

    sendProgress(0.0, 'Hotspot regions', 'Loading cells')
    cells = usable(load_tagged(annotationClient, datasetId,
                               settings.cell_tags), settings.run_tag)
    if not cells:
        _fail('No cells found', ValueError(
            f'No points or polygons with tag(s) '
            f'{", ".join(settings.cell_tags)}. Nothing was changed; the '
            f'previous run is kept.'))
    known = {a['_id']: a for a in cells}
    cell_points = centroids(cells)
    by_location = OrderedDict()
    for i, annotation in enumerate(cells):
        by_location.setdefault(location_key(annotation), []).append(i)
    locations = sorted(by_location)

    regions = []  # dicts: location, polygon, label, member_ids
    grids, percentiles, property_label = {}, None, None

    if settings.property_mode:
        values = None
        if settings.needs_values:
            try:
                properties = load_properties(annotationClient, datasetId,
                                             params)
                prop, subkeys = resolve_property(settings.property_path,
                                                 properties)
                property_label = '/'.join([prop['name'].strip()] + subkeys)
                sendProgress(0.1, 'Hotspot regions', 'Loading property values')
                cell_ids = [a['_id'] for a in cells]
                raw = fetch_values(annotationClient, datasetId, cell_ids,
                                   prop['_id'], subkeys,
                                   label=prop['name'].strip())
                values = np.array([
                    _as_finite(raw.get(a['_id'])) for a in cells],
                    dtype=object)
                has_value = np.array([v is not None for v in values])
                if not has_value.any():
                    # A misspelled sub-key reads as "no values": say so.
                    raise ValueError(sub_key_hint(
                        annotationClient, datasetId, cell_ids, prop['_id'],
                        subkeys, prop['name'].strip()))
            except ValueError as exc:
                _fail('Could not read the property', exc)
            dropped = int((~has_value).sum())
            if dropped:
                sendWarning(
                    f'{dropped} cells have no usable value',
                    info=f'{dropped} of {len(cells)} cells have no finite '
                         f'value for {property_label}; they are left out of '
                         f'the map but can still be region members.')
            values = np.array([v if v is not None else np.nan
                               for v in values], dtype=np.float64)

        for n, location in enumerate(locations):
            sendProgress(0.2 + 0.4 * n / len(locations), 'Hotspot regions',
                         f'Smoothing {map_key(location)}')
            rows = np.array(by_location[location])
            if values is not None:
                rows = rows[np.isfinite(values[rows])]
            if len(rows) == 0:
                continue
            try:
                grid = hotspot.smooth_map(
                    cell_points[rows],
                    None if values is None else values[rows],
                    radius_px, size_x, size_y, statistic=settings.statistic,
                    cutoff=settings.cutoff, pixel_area=pixel_area)
            except ValueError as exc:
                _fail('Could not compute the map', exc)
            if grid.support.any():
                grids[location] = grid
        if not grids:
            _fail('Nothing to map', ValueError(
                'No cell contributes to the map. Nothing was changed; the '
                'previous run is kept.'))
        percentiles = hotspot.pooled_percentiles(
            [g.values for g in grids.values()])

        if settings.create_regions:
            selected_masks = OrderedDict()  # label -> masks over locations
            for n, (location, grid) in enumerate(grids.items()):
                sendProgress(0.6 + 0.2 * n / len(grids), 'Hotspot regions',
                             f'Finding regions in {map_key(location)}')
                rows = np.array(by_location[location])
                selections = hotspot.select_regions(
                    grid.values, settings.threshold_type, settings.threshold,
                    percentiles)
                for selection in selections:
                    selected_masks.setdefault(selection.label, []).append(
                        selection.mask)
                groups = hotspot.masks_to_regions(
                    [s.mask for s in selections], grid.h, bounds=bounds,
                    min_area_px=min_area_px)
                found = [(selection, region)
                         for selection, group in zip(selections, groups)
                         for region in group]
                # All of the location's regions at once, so a cell on the
                # edge two regions (or bands) share joins only one.
                members = hotspot.points_in_polygons(
                    [region.outline for _, region in found],
                    cell_points[rows])
                for (selection, region), idx in zip(found, members):
                    regions.append({
                        'location': location, 'polygon': region.polygon,
                        'label': selection.label,
                        'member_ids': [cells[i]['_id'] for i in rows[idx]],
                    })
            warn_about_ties(settings, list(grids.values()), selected_masks)
    else:
        seeds = usable(load_tagged(annotationClient, datasetId,
                                   settings.seed_tags), settings.run_tag)
        if not seeds:
            _fail('No seed cells found', ValueError(
                f'No points or polygons with seed tag(s) '
                f'{", ".join(settings.seed_tags)}. Nothing was changed; the '
                f'previous run is kept.'))
        for annotation in seeds:
            known.setdefault(annotation['_id'], annotation)
        seeds_by_location = OrderedDict()
        for annotation in seeds:
            seeds_by_location.setdefault(location_key(annotation),
                                         []).append(annotation)
        for n, location in enumerate(sorted(seeds_by_location)):
            sendProgress(0.2 + 0.6 * n / len(seeds_by_location),
                         'Hotspot regions', f'Growing regions in '
                         f'{map_key(location)}')
            located = seeds_by_location[location]
            found = hotspot.proximity_regions(
                [seed_geometry(a) for a in located], radius_px,
                min_seeds=settings.min_seeds, min_area_px=min_area_px,
                bounds=bounds)
            rows = np.array(by_location.get(location, []), dtype=np.int64)
            members = hotspot.points_in_polygons(
                [r.polygon for r in found], cell_points[rows])
            for region, idx in zip(found, members):
                member_ids = [cells[i]['_id'] for i in rows[idx]]
                member_ids += [located[i]['_id'] for i in region.seed_indices]
                regions.append({'location': location,
                                'polygon': region.polygon, 'label': None,
                                'member_ids': _unique(member_ids)})

    description = describe(settings, unit, property_label)
    if len(regions) > MAX_REGIONS:
        _fail('Too many regions', ValueError(
            f'This run would create {len(regions)} regions (the limit is '
            f'{MAX_REGIONS}). The radius is probably much smaller than the '
            f'spacing between cells; increase the radius or the minimum '
            f'region area, or turn off Create regions to look at the map '
            f'first.'))

    # --- Writes: this run first, then delete the previous run's. ---
    sendProgress(0.8, 'Hotspot regions', 'Saving')
    written = []
    if settings.create_regions:
        old = (previous_regions(annotationClient, datasetId, settings.run_tag)
               if settings.replace else [])
        old_ids = [a['_id'] for a in old]
        strip_tags = _unique(
            t[len(MEMBER_TAG_PREFIX):] for a in old for t in a['tags']
            if t.startswith(MEMBER_TAG_PREFIX))

        if not regions:
            sendWarning('No regions found',
                        info=f'No region passed the threshold and size '
                             f'limits ({description}).')
        created = []
        if regions:
            new_annotations = []
            for region in regions:
                tags = settings.output_tags + [description]
                if region['label']:
                    tags.append(region['label'])
                tags.append(settings.run_tag)
                if settings.member_tag:
                    tags.append(MEMBER_TAG_PREFIX + settings.member_tag)
                XY, Z, Time = region['location']
                new_annotations.append({
                    'tags': _unique(tags), 'shape': 'polygon',
                    'channel': settings.channel,
                    'location': {'XY': XY, 'Z': Z, 'Time': Time},
                    'datasetId': datasetId,
                    'coordinates': hotspot.exterior_coordinates(
                        region['polygon']),
                })
            created = annotationClient.createMultipleAnnotations(
                new_annotations) or []

        if settings.connect and created:
            connections = []
            for region, annotation in zip(regions, created):
                tags = _unique(settings.output_tags + [description]
                               + ([region['label']] if region['label']
                                  else []))
                connections.extend({
                    'parentId': annotation['_id'], 'childId': child,
                    'datasetId': datasetId, 'tags': tags,
                } for child in region['member_ids'])
            for chunk in _chunks(connections, CONNECTION_BATCH_SIZE):
                annotationClient.createMultipleConnections(chunk)

        # Deleting a region also deletes its connections.
        for chunk in _chunks(old_ids, DELETE_BATCH_SIZE):
            annotationClient.deleteMultipleAnnotations(chunk)

        member_ids = _unique(m for r in regions for m in r['member_ids'])
        if strip_tags or (settings.member_tag and member_ids):
            update_member_tags(annotationClient, datasetId, strip_tags,
                               settings.member_tag, member_ids, known,
                               skip_ids=set(old_ids))
        written.append(f'{len(regions)} regions')

    if settings.property_mode and settings.save_map:
        first = next(iter(grids.values()))
        finite = np.concatenate([g.values[np.isfinite(g.values)]
                                 for g in grids.values()])
        # Density has no property: "Cell density", not "Cell density density".
        name_label = (f'{property_label} {settings.statistic.lower()}'
                      if property_label else 'Cell density')
        meta = {
            'version': MAP_VERSION,
            'toolId': settings.tool_id,
            'name': f'{name_label}, {_fmt(settings.radius)} {unit}',
            'property': property_label,
            'statistic': settings.statistic,
            'cutoff': (settings.cutoff
                       if settings.statistic == 'Fraction above cutoff'
                       else None),
            'cellTags': settings.cell_tags,
            'radius': settings.radius,
            'radiusUnit': unit,
            'gridSpacingPx': float(first.h),
            'originPx': [0, 0],
            'shape': [int(first.shape[0]), int(first.shape[1])],
            'locations': [{'XY': loc[0], 'Z': loc[1], 'Time': loc[2],
                           'key': map_key(loc)} for loc in grids],
            'valueRange': [float(finite.min()), float(finite.max())],
            'percentiles': percentiles,
            'units': map_units(settings.statistic, unit),
        }
        item_id = upload_map(gc, datasetId, settings, grids, meta)
        if settings.replace:
            delete_previous_maps(gc, datasetId, settings.tool_id,
                                 keep=item_id)
        written.append('map saved')

    sendProgress(1.0, 'Hotspot regions', ', '.join(written))


def warn_about_ties(settings, grids, selected_masks):
    """Warn when ties at a cutoff make the selected share of tissue differ
    from the requested one (spec §8: the map panel shows both)."""
    arrays = [g.values for g in grids]
    if settings.threshold_type in hotspot.PERCENT_TYPES:
        requested = float(settings.threshold)
        selected = hotspot.selected_percent(arrays, selected_masks[None])
        if abs(selected - requested) > TIE_WARNING_POINTS:
            sendWarning(
                'Ties at the cutoff',
                info=f'{_fmt(requested)}% of tissue requested, '
                     f'{selected:.0f}% selected: many grid cells share the '
                     f'cutoff value (ties), so the regions cover a different '
                     f'share than requested.')
    elif settings.threshold_type == 'Quantile bands (5)':
        shares = {label: hotspot.selected_percent(arrays, masks)
                  for label, masks in selected_masks.items()}
        expected = 100.0 / hotspot.NUM_BANDS
        if any(abs(share - expected) > TIE_WARNING_POINTS
               for share in shares.values()):
            listed = ', '.join(f'{label} {share:.0f}%'
                               for label, share in shares.items())
            sendWarning(
                'Ties between bands',
                info=f'Each band should hold {_fmt(expected)}% of tissue, '
                     f'but tied values give {listed}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hotspot regions')
    parser.add_argument('--datasetId', type=str, required=False, action='store')
    parser.add_argument('--apiUrl', type=str, required=True, action='store')
    parser.add_argument('--token', type=str, required=True, action='store')
    parser.add_argument('--request', type=str, required=True, action='store')
    parser.add_argument('--parameters', type=str, required=True,
                        action='store')
    args = parser.parse_args(sys.argv[1:])
    params = json.loads(args.parameters)

    match args.request:
        case 'compute':
            compute(args.datasetId, args.apiUrl, args.token, params)
        case 'interface':
            interface(params['image'], args.apiUrl, args.token)
