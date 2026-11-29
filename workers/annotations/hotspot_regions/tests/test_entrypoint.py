"""Tests of the worker entry point against an in-memory fake of the server.

Spec: NimbusImage codebaseDocumentation/HOTSPOT_REGIONS_WORKER.md (§3, §5, §6).
"""
import io
import json
import math
import os
import urllib.parse
import zipfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import entrypoint
import hotspot


# --- An in-memory Nimbus ------------------------------------------------------

class FakeGirder:
    """The girder_client calls the worker makes, backed by dicts."""

    def __init__(self, server):
        self.server = server

    def get(self, path, parameters=None):
        if path.startswith('upenn_collection/'):
            configuration_id = path.split('/')[1]
            if configuration_id not in self.server.configurations:
                raise entrypoint.HttpError(
                    400, 'Invalid upenn_collection id', path, 'GET')
            return self.server.configurations[configuration_id]
        raise AssertionError(f'unexpected GET {path}')

    def post(self, path, json=None, parameters=None):
        if path == 'annotation_property/batch':
            self.server.property_batch_calls += 1
            return [self.server.properties[i] for i in json['ids']
                    if i in self.server.properties]
        if path == 'annotation_property_values/batch':
            self.server.value_batch_sizes.append(len(json['annotationIds']))
            assert json['datasetId'] == self.server.dataset_id
            out = []
            for annotation_id in json['annotationIds']:
                values = self.server.values.get(annotation_id)
                if values is None:
                    continue
                projected = {}
                for path_ in json['propertyPaths']:
                    node, target = values, projected
                    for key in path_[:-1]:
                        if not isinstance(node, dict) or key not in node:
                            break
                        node = node[key]
                        target = target.setdefault(key, {})
                    else:
                        if isinstance(node, dict) and path_[-1] in node:
                            target[path_[-1]] = node[path_[-1]]
                out.append({'annotationId': annotation_id,
                            'values': projected})
            return out
        raise AssertionError(f'unexpected POST {path}')

    def put(self, path, json=None, parameters=None):
        assert path == 'upenn_annotation/multiple'
        self.server.tag_updates.append(json)
        for update in json:
            assert set(update) == {'_id', 'tags'}
            self.server.annotations[update['_id']]['tags'] = list(
                update['tags'])

    def delete(self, path, parameters=None):
        assert path.startswith('item/')
        self.server.deleted_items.append(path.split('/')[1])
        del self.server.items[path.split('/')[1]]

    def listItem(self, folderId, name=None, limit=None, offset=None):
        assert folderId == self.server.dataset_id
        return iter([dict(item) for item in self.server.items.values()])

    def uploadFileToFolder(self, folderId, filepath, **kwargs):
        assert folderId == self.server.dataset_id
        if self.server.fail_upload:
            raise RuntimeError('upload failed')
        item_id = f'item{len(self.server.items) + 100}'
        with open(filepath, 'rb') as f:
            data = f.read()
        self.server.items[item_id] = {
            '_id': item_id, 'name': os.path.basename(filepath),
            'meta': {}, 'data': data}
        return {'_id': f'file-{item_id}', 'itemId': item_id}

    def addMetadataToItem(self, itemId, metadata):
        self.server.items[itemId]['meta'].update(metadata)
        return self.server.items[itemId]


class FakeAnnotationClient:
    def __init__(self, server):
        self.server = server
        self.client = FakeGirder(server)

    def getAnnotationsByDatasetId(self, datasetId, shape=None, tags=None,
                                  limit=None, offset=0):
        assert limit is None, 'an explicit limit truncates the dataset'
        assert datasetId == self.server.dataset_id
        # The real client pastes `tags` into the URL as is ("&tags=" + tags),
        # and the server decodes the query string: model both.
        url = f'upenn_annotation?datasetId={datasetId}'
        if tags:
            url = f'{url}&tags={tags}'
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        wanted = json.loads(query['tags'][0]) if tags else []
        self.server.annotation_queries.append((shape, wanted))
        out = []
        for annotation in self.server.annotations.values():
            if shape and annotation['shape'] != shape:
                continue
            # The server's filter is $all: every requested tag must be present.
            if not set(wanted) <= set(annotation['tags']):
                continue
            out.append(json.loads(json.dumps(annotation)))
        return out

    def getDatasetViewsByDatasetId(self, datasetId):
        return [{'configurationId': c} for c in
                list(self.server.configurations) + self.server.stale_views]

    def createMultipleAnnotations(self, annotations):
        if self.server.fail_create:
            raise RuntimeError('create failed')
        self.server.create_calls += 1
        created = []
        for annotation in annotations:
            new = dict(annotation, _id=f'new{len(self.server.annotations)}')
            self.server.annotations[new['_id']] = new
            self.server.created.append(new)
            created.append(new)
        return created

    def deleteMultipleAnnotations(self, annotationIds):
        self.server.deleted_annotations.extend(annotationIds)
        for annotation_id in annotationIds:
            del self.server.annotations[annotation_id]

    def createMultipleConnections(self, connections):
        for connection in connections:
            # The server rejects a connection to an object that is gone.
            assert connection['parentId'] in self.server.annotations
            assert connection['childId'] in self.server.annotations
        self.server.connections.extend(connections)
        return connections


class FakeServer:
    dataset_id = 'ds1'

    def __init__(self):
        self.annotations = {}
        self.values = {}
        self.properties = {}
        self.configurations = {}
        self.items = {}
        self.created = []
        self.create_calls = 0
        self.deleted_annotations = []
        self.deleted_items = []
        self.connections = []
        self.tag_updates = []
        self.annotation_queries = []
        self.property_batch_calls = 0
        self.value_batch_sizes = []
        self.stale_views = []
        self.fail_upload = False
        self.fail_create = False

    def add_point(self, x, y, tags, XY=0, Z=0, Time=0, values=None):
        annotation_id = f'a{len(self.annotations)}'
        self.annotations[annotation_id] = {
            '_id': annotation_id, 'shape': 'point', 'tags': list(tags),
            'channel': 0, 'datasetId': self.dataset_id,
            'location': {'XY': XY, 'Z': Z, 'Time': Time},
            'coordinates': [{'x': float(x), 'y': float(y), 'z': 0}]}
        if values is not None:
            self.values[annotation_id] = values
        return annotation_id

    def add_polygon(self, coords, tags, XY=0, Z=0, Time=0, values=None):
        annotation_id = f'a{len(self.annotations)}'
        self.annotations[annotation_id] = {
            '_id': annotation_id, 'shape': 'polygon', 'tags': list(tags),
            'channel': 0, 'datasetId': self.dataset_id,
            'location': {'XY': XY, 'Z': Z, 'Time': Time},
            'coordinates': [{'x': float(x), 'y': float(y)} for x, y in coords]}
        if values is not None:
            self.values[annotation_id] = values
        return annotation_id

    def add_property(self, property_id, name, configuration='cfg1'):
        self.properties[property_id] = {'_id': property_id, 'name': name}
        self.configurations.setdefault(
            configuration, {'_id': configuration,
                            'meta': {'propertyIds': []}})
        self.configurations[configuration]['meta']['propertyIds'].append(
            property_id)

    def map_items(self):
        return [item for item in self.items.values()
                if 'nimbusScalarMap' in item['meta']]


def interface_values(**overrides):
    values = {
        'Mode': 'Property hotspot',
        'Cell tags': ['cell'],
        'Property': '',
        'Statistic': 'Mean',
        'Cutoff': 0,
        'Seed tags': [],
        'Radius (µm)': 20,
        'Threshold type': 'Top percent of tissue',
        'Threshold': 20,
        'Min seed cells per region': 1,
        'Min region area (µm²)': 0,
        'Connect members to region': True,
        'Tag members': '',
        'Save map layer': True,
        'Create regions': True,
        'Replace previous run': True,
    }
    values.update(overrides)
    return values


def make_params(pixel_size=None, tool_id='tool1', tags=('hotspot',), **wi):
    if pixel_size is None:
        pixel_size = {'unit': 'µm', 'value': 1.0}
    return {
        'id': tool_id, 'name': 'Hotspot Regions', 'image': 'hotspot',
        'channel': 0, 'tags': list(tags),
        'tile': {'XY': 0, 'Z': 0, 'Time': 0},
        'assignment': {'XY': 0, 'Z': 0, 'Time': 0},
        'connectTo': {'tags': [], 'layer': None, 'channel': None},
        'workerInterface': interface_values(**wi),
        'scales': {'pixelSize': pixel_size,
                   'zStep': {'unit': 'µm', 'value': 1},
                   'tStep': {'unit': 's', 'value': 1}},
    }


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def run(server):
    """Run compute() against the fake server; returns the messages sent."""
    def _run(params, size=(1000, 1000)):
        messages = {'error': [], 'warning': [], 'titles': []}

        # annotation_client.utils: send{Error,Warning}(message, title=..., info=None)
        def record(kind, default_title):
            def send(message, title=default_title, info=None):
                messages[kind].append((message, info))
                messages['titles'].append(title)
            return send

        tile_client = MagicMock()
        tile_client.tiles = {'sizeX': size[0], 'sizeY': size[1],
                             'IndexRange': {'IndexXY': 2}}
        with patch.object(entrypoint.annotations,
                          'UPennContrastAnnotationClient',
                          return_value=FakeAnnotationClient(server)), \
                patch.object(entrypoint.tiles, 'UPennContrastDataset',
                             return_value=tile_client), \
                patch.object(entrypoint, 'sendError',
                             side_effect=record('error', 'Error')), \
                patch.object(entrypoint, 'sendWarning',
                             side_effect=record('warning', 'Warning')), \
                patch.object(entrypoint, 'sendProgress'):
            entrypoint.compute(server.dataset_id, 'http://api', 'token',
                               params)
        return messages
    return _run


def blob_field(server, rng, value_key='Area', tags=('cell',), XY=0):
    """Small cells everywhere, large cells in a disk around (300, 300)."""
    ids = []
    for x in np.arange(5, 1000, 10):
        for y in np.arange(5, 1000, 10):
            px = x + rng.uniform(-3, 3)
            py = y + rng.uniform(-3, 3)
            large = math.hypot(px - 300, py - 300) < 150
            area = 100.0 if large else 10.0 + rng.normal(0, 0.3)
            ids.append(server.add_point(
                px, py, tags, XY=XY,
                values={'propBM': {value_key: area, 'Perimeter': 1.0}}))
    return ids


def read_npz(item):
    return np.load(io.BytesIO(item['data']))


# --- Interface -----------------------------------------------------------------

def test_interface_has_every_field_compute_reads_with_display_orders():
    client = MagicMock()
    with patch.object(entrypoint.workers, 'UPennContrastWorkerPreviewClient',
                      return_value=client):
        entrypoint.interface('img', 'http://api', 'token')
    image, fields = client.setWorkerImageInterface.call_args[0]
    assert image == 'img'
    assert list(fields)[0] == 'Hotspot regions'
    assert fields['Hotspot regions']['type'] == 'notes'
    for name in interface_values():
        assert name in fields, name
    orders = [field['displayOrder'] for field in fields.values()]
    assert len(set(orders)) == len(orders)
    assert fields['Mode']['items'] == hotspot.MODES
    assert fields['Statistic']['items'] == hotspot.STATISTICS
    assert fields['Threshold type']['items'] == hotspot.THRESHOLD_TYPES
    assert fields['Cell tags']['type'] == 'tags'
    assert fields['Seed tags']['type'] == 'tags'
    spec_defaults = {
        'Mode': 'Property hotspot', 'Property': '', 'Statistic': 'Mean',
        'Cutoff': 0, 'Radius (µm)': 50,
        'Threshold type': 'Top percent of tissue', 'Threshold': 20,
        'Min seed cells per region': 1, 'Min region area (µm²)': 0,
        'Connect members to region': True, 'Tag members': '',
        'Save map layer': True, 'Create regions': True,
        'Replace previous run': True,
    }
    for name, value in spec_defaults.items():
        assert fields[name].get('default') == value, name


# --- 11. Interface pitfalls ----------------------------------------------------

@pytest.mark.parametrize('field', ['Mode', 'Statistic', 'Threshold type'])
def test_null_select_is_an_error_and_the_job_fails(server, run, field):
    blob_field(server, np.random.default_rng(0))
    with pytest.raises(ValueError):
        run(make_params(**{field: None}))
    assert server.created == [] and server.map_items() == []


def test_stale_select_value_is_an_error(server, run):
    with pytest.raises(ValueError):
        run(make_params(Statistic='Median'))


@pytest.mark.parametrize('tags', [[], None, '', {'tags': ['cell']}, 'cell'])
def test_cell_tags_must_be_a_non_empty_list(server, run, tags):
    with pytest.raises(ValueError):
        run(make_params(**{'Cell tags': tags}))


def test_compute_sends_error_then_raises(server):
    errors = []
    with patch.object(entrypoint, 'sendError',
                      side_effect=lambda m, info=None: errors.append(m)):
        with pytest.raises(ValueError):
            entrypoint.compute('ds1', 'http://api', 'token',
                               make_params(Mode=None))
    assert errors


def test_proximity_mode_needs_seed_tags(server, run):
    with pytest.raises(ValueError):
        run(make_params(Mode='Proximity to tag', **{'Seed tags': []}))


@pytest.mark.parametrize('field,value', [
    ('Radius (µm)', 0), ('Radius (µm)', -3), ('Radius (µm)', None),
    ('Threshold', None), ('Min region area (µm²)', -1),
    ('Min seed cells per region', 0),
])
def test_bad_numbers_are_errors(server, run, field, value):
    with pytest.raises(ValueError):
        run(make_params(**{field: value}))


def test_missing_tool_id_is_an_error(server, run):
    with pytest.raises(ValueError):
        run(make_params(tool_id=None))


# --- 9. Property resolution -----------------------------------------------------

PROPERTIES = [
    {'_id': 'p1', 'name': 'Blob metrics'},
    {'_id': 'p2', 'name': 'Blob intensity'},
    {'_id': 'p3', 'name': 'Point count'},
]


def test_resolves_a_nested_path_case_insensitively():
    prop, keys = entrypoint.resolve_property(' blob METRICS / Area ',
                                             PROPERTIES)
    assert prop['_id'] == 'p1' and keys == ['Area']
    prop, keys = entrypoint.resolve_property('Point count', PROPERTIES)
    assert prop['_id'] == 'p3' and keys == []


def test_unknown_property_lists_the_available_names():
    with pytest.raises(ValueError) as info:
        entrypoint.resolve_property('Blob area', PROPERTIES)
    for name in ('Blob metrics', 'Blob intensity', 'Point count'):
        assert name in str(info.value)


def test_ambiguous_property_name_is_an_error():
    properties = PROPERTIES + [{'_id': 'p9', 'name': 'blob metrics'}]
    with pytest.raises(ValueError, match='more than one'):
        entrypoint.resolve_property('Blob metrics/Area', properties)


def test_a_path_that_stops_at_a_dict_lists_the_sub_keys():
    values = {'p2': {'0': {'MeanIntensity': 3}, '1': {'MeanIntensity': 4}}}
    with pytest.raises(ValueError) as info:
        entrypoint.value_at_path(values, 'p2', [])
    assert "'0'" in str(info.value) and "'1'" in str(info.value)
    with pytest.raises(ValueError, match='MeanIntensity'):
        entrypoint.value_at_path(values, 'p2', ['0'])
    assert entrypoint.value_at_path(values, 'p2', ['1', 'MeanIntensity']) == 4
    assert entrypoint.value_at_path(values, 'p2', ['7', 'MeanIntensity']) is None
    assert entrypoint.value_at_path({}, 'p2', ['1']) is None


def test_unknown_property_fails_the_job_and_deletes_nothing(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    old = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    with pytest.raises(ValueError):
        run(make_params(Property='Blob size'))
    assert old in server.annotations and server.deleted_annotations == []


def test_property_values_are_fetched_in_one_property_call_and_chunked(
        server, run, monkeypatch):
    monkeypatch.setattr(entrypoint, 'VALUE_BATCH_SIZE', 3000)
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    server.add_property('other', 'Other', configuration='cfg2')
    run(make_params(Property='Blob metrics/Area'))
    assert server.property_batch_calls == 1
    assert max(server.value_batch_sizes) <= 3000
    assert sum(server.value_batch_sizes) == 10000


# --- End to end: property mode ---------------------------------------------------

def test_property_hotspot_creates_region_connections_tags_and_map(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    messages = run(make_params(Property='Blob metrics/Area',
                               **{'Threshold': 5, 'Tag members': 'in hotspot'}))
    assert messages['error'] == []

    regions = [a for a in server.created if a['shape'] == 'polygon']
    assert server.create_calls == 1
    assert len(regions) == 1
    region = regions[0]
    assert 'hotspot' in region['tags']
    assert 'hotspot-run:tool1' in region['tags']
    assert any(t.startswith('hotspot: Blob metrics/Area mean top 5%')
               and '20 µm' in t for t in region['tags'])
    assert region['location'] == {'XY': 0, 'Z': 0, 'Time': 0}
    assert region['channel'] == 0 and region['datasetId'] == 'ds1'
    xs = [c['x'] for c in region['coordinates']]
    ys = [c['y'] for c in region['coordinates']]
    assert 150 < np.mean(xs) < 450 and 150 < np.mean(ys) < 450

    members = {c['childId'] for c in server.connections}
    assert {c['parentId'] for c in server.connections} == {region['_id']}
    assert all(c['datasetId'] == 'ds1' for c in server.connections)
    tagged = {a['_id'] for a in server.annotations.values()
              if 'in hotspot' in a['tags']}
    assert tagged == members
    assert len(server.tag_updates) >= 1
    # A member keeps the tags it had.
    assert all('cell' in server.annotations[m]['tags'] for m in members)

    (item,) = server.map_items()
    assert item['name'] == 'hotspot_map_tool1.npz'
    meta = item['meta']['nimbusScalarMap']
    assert meta['version'] == 1 and meta['toolId'] == 'tool1'
    assert meta['property'] == 'Blob metrics/Area'
    assert meta['statistic'] == 'Mean' and meta['cutoff'] is None
    assert meta['cellTags'] == ['cell']
    assert meta['radius'] == 20 and meta['radiusUnit'] == 'µm'
    assert meta['locations'] == [
        {'XY': 0, 'Z': 0, 'Time': 0, 'key': 'xy0_z0_t0'}]


def test_cells_with_any_of_the_cell_tags_are_used(server, run):
    rng = np.random.default_rng(0)
    for i, x in enumerate(np.arange(5, 1000, 10)):
        for y in np.arange(5, 1000, 10):
            server.add_point(x, y, ['a'] if i % 2 else ['b'])
    run(make_params(**{'Cell tags': ['a', 'b'], 'Statistic': 'Density',
                       'Create regions': False}))
    (item,) = server.map_items()
    arr = read_npz(item)['xy0_z0_t0']
    # Columns of 'a' and 'b' alternate, one cell per 100 µm²: with both tags
    # the interior density is 0.01 cells/µm² (0.005 with one tag only).
    rows, cols = arr.shape
    interior = arr[rows // 4: 3 * rows // 4, cols // 4: 3 * cols // 4]
    assert interior.mean() == pytest.approx(0.01, rel=0.03)


def test_non_finite_and_missing_values_are_dropped_with_a_warning(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    server.add_point(10, 10, ['cell'], values={'propBM': {'Area': None}})
    server.add_point(20, 10, ['cell'])  # no value at all
    server.add_point(30, 10, ['cell'], values={'propBM': {'Area': 'NaN'}})
    messages = run(make_params(Property='Blob metrics/Area'))
    assert any(m == '3 cells have no usable value'
               for m, _ in messages['warning'])


def test_no_cells_fails_and_keeps_the_previous_run(server, run):
    server.add_point(10, 10, ['other'])
    mine = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    with pytest.raises(ValueError, match='cell'):
        run(make_params(Statistic='Density'))
    assert server.created == [] and server.map_items() == []
    assert mine in server.annotations


def test_empty_threshold_warns(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    messages = run(make_params(Property='Blob metrics/Area',
                               **{'Threshold type': 'Value at least',
                                  'Threshold': 1e6}))
    assert server.created == []
    assert any('threshold' in m.lower() or 'region' in m.lower()
               for m, _ in messages['warning'])


# --- 14. The saved map --------------------------------------------------------------

def test_saved_map_follows_the_layer_contract(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng, XY=0)
    blob_field(server, rng, XY=1)
    server.add_property('propBM', 'Blob metrics')
    run(make_params(Property='Blob metrics/Area'))
    (item,) = server.map_items()
    meta = item['meta']['nimbusScalarMap']
    archive = read_npz(item)
    keys = [loc['key'] for loc in meta['locations']]
    assert sorted(archive.files) == sorted(keys) == ['xy0_z0_t0', 'xy1_z0_t0']
    # Only stored or deflated members, as the layer requires.
    with zipfile.ZipFile(io.BytesIO(item['data'])) as zf:
        assert {i.compress_type for i in zf.infolist()} <= {
            zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
    pooled = []
    for key in keys:
        arr = archive[key]
        assert arr.dtype == np.float32 and arr.ndim == 2
        assert list(arr.shape) == meta['shape']
        assert not np.isinf(arr).any()
        assert np.isnan(arr).any() or np.isfinite(arr).all()
        pooled.append(arr[np.isfinite(arr)])
    pooled = np.concatenate(pooled)
    assert meta['valueRange'] == [float(pooled.min()), float(pooled.max())]
    assert len(meta['percentiles']) == 101
    assert meta['percentiles'] == hotspot.pooled_percentiles(
        [archive[k] for k in keys])
    assert meta['gridSpacingPx'] > 0 and meta['originPx'] == [0, 0]
    rows, cols = meta['shape']
    assert rows * cols <= 32 * 1024 * 1024
    assert rows == math.ceil(1000 / meta['gridSpacingPx'])
    assert meta['name'] == 'Blob metrics/Area mean, 20 µm'
    assert meta['units'] is not None
    json.dumps(meta, allow_nan=False)

    # The regions were cut at percentiles[80], the layer's "top 20%".
    regions = [a for a in server.created if a['shape'] == 'polygon']
    assert regions
    assert all(any('top 20%' in t for t in r['tags']) for r in regions)


def test_regions_use_the_stored_percentile_as_the_top_percent_cutoff(
        server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    captured = {}
    original = hotspot.select_regions

    def spy(values, threshold_type, threshold, percentiles):
        selections = original(values, threshold_type, threshold, percentiles)
        captured['cutoff'] = selections[0].cutoff
        return selections

    with patch.object(entrypoint.hotspot, 'select_regions', side_effect=spy):
        run(make_params(Property='Blob metrics/Area'))
    (item,) = server.map_items()
    assert captured['cutoff'] == item['meta']['nimbusScalarMap'][
        'percentiles'][80]


def test_create_regions_off_saves_the_map_and_no_annotations(server, run):
    rng = np.random.default_rng(0)
    ids = blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    run(make_params(Property='Blob metrics/Area',
                    **{'Create regions': False, 'Tag members': 'x'}))
    assert server.create_calls == 0 and server.connections == []
    assert server.tag_updates == []
    assert len(server.map_items()) == 1


def test_save_map_off_uploads_nothing(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    run(make_params(Property='Blob metrics/Area',
                    **{'Save map layer': False}))
    assert server.map_items() == [] and server.created


def test_fraction_above_cutoff_records_its_cutoff(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    run(make_params(Property='Blob metrics/Area',
                    Statistic='Fraction above cutoff', Cutoff=50,
                    **{'Threshold type': 'Value at least', 'Threshold': 0.75}))
    meta = server.map_items()[0]['meta']['nimbusScalarMap']
    assert meta['cutoff'] == 50 and meta['units'] == 'fraction'
    assert 0 <= meta['valueRange'][0] <= meta['valueRange'][1] <= 1
    regions = [a for a in server.created if a['shape'] == 'polygon']
    assert len(regions) == 1


def test_density_needs_no_property(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    run(make_params(Statistic='Density', Property='ignored/anyway',
                    **{'Create regions': False}))
    meta = server.map_items()[0]['meta']['nimbusScalarMap']
    assert meta['statistic'] == 'Density' and meta['property'] is None
    assert meta['units'] == 'cells/µm²'
    # Named for what it shows, not "Cell density density".
    assert meta['name'] == 'Cell density, 20 µm'
    assert server.value_batch_sizes == []


def test_mean_without_a_property_is_an_error(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    with pytest.raises(ValueError):
        run(make_params(Statistic='Mean', Property=''))


def test_quantile_bands_tag_each_band(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    run(make_params(Property='Blob metrics/Area',
                    **{'Threshold type': 'Quantile bands (5)'}))
    bands = {t for a in server.created for t in a['tags']
             if t.startswith('band ')}
    assert bands == {'band 1', 'band 2', 'band 3', 'band 4', 'band 5'}
    # Every cell lies in exactly one band.
    children = [c['childId'] for c in server.connections]
    assert len(children) == len(set(children))


# --- 7. Units ------------------------------------------------------------------------

def test_missing_scale_warns_and_uses_pixels(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    params = make_params(Property='Blob metrics/Area')
    params['scales'] = {}
    messages = run(params)
    assert any('pixel' in (m + (info or '')).lower()
               for m, info in messages['warning'])
    meta = server.map_items()[0]['meta']['nimbusScalarMap']
    assert meta['radiusUnit'] == 'px'
    assert any('20 px' in t for a in server.created for t in a['tags'])


def test_min_region_area_is_in_square_micrometres(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    # The disk is ~70,000 px^2 = 17,500 um^2 at 0.5 um/px.
    run(make_params(pixel_size={'unit': 'µm', 'value': 0.5},
                    Property='Blob metrics/Area', Threshold=5,
                    **{'Radius (µm)': 10, 'Min region area (µm²)': 30000}))
    assert [a for a in server.created if a['shape'] == 'polygon'] == []


# --- 10. Re-running ---------------------------------------------------------------

def test_replace_deletes_only_this_tools_regions_and_map(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    tri = [(0, 0), (5, 0), (5, 5)]
    mine = server.add_polygon(tri, ['hotspot-run:tool1', 'hotspot'])
    other_tool = server.add_polygon(tri, ['hotspot-run:tool2', 'hotspot'])
    users = server.add_polygon(tri, ['hotspot', 'cell'])
    prefixed = server.add_polygon(tri, ['hotspot-run:tool1x'])
    server.items['old'] = {'_id': 'old', 'name': 'hotspot_map_tool1.npz',
                           'meta': {'nimbusScalarMap': {'toolId': 'tool1'}}}
    server.items['other'] = {'_id': 'other', 'name': 'x.npz',
                             'meta': {'nimbusScalarMap': {'toolId': 'tool2'}}}
    server.items['plain'] = {'_id': 'plain', 'name': 'image.tiff', 'meta': {}}

    run(make_params(Property='Blob metrics/Area'))
    assert server.deleted_annotations == [mine]
    for kept in (other_tool, users, prefixed):
        assert kept in server.annotations
    assert server.deleted_items == ['old']
    assert {'other', 'plain'} <= set(server.items)


def test_replace_off_keeps_the_previous_run(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    mine = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    server.items['old'] = {'_id': 'old', 'name': 'hotspot_map_tool1.npz',
                           'meta': {'nimbusScalarMap': {'toolId': 'tool1'}}}
    run(make_params(Property='Blob metrics/Area',
                    **{'Replace previous run': False}))
    assert mine in server.annotations and 'old' in server.items


def test_rerun_removes_the_previous_member_tag_and_does_not_pile_up(
        server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    # Outside the hotspot, tagged by hand with the name the tool will use.
    manual = server.add_point(990, 990, ['cell', 'old tag'])
    run(make_params(Property='Blob metrics/Area',
                    **{'Tag members': 'old tag', 'Threshold': 5}))
    first_regions = len([a for a in server.annotations.values()
                         if 'hotspot-run:tool1' in a['tags']])
    first_members = {c['childId'] for c in server.connections}
    assert first_members and manual not in first_members
    assert {a['_id'] for a in server.annotations.values()
            if 'old tag' in a['tags']} == first_members | {manual}

    run(make_params(Property='Blob metrics/Area',
                    **{'Tag members': 'new tag', 'Threshold': 5}))
    regions = [a for a in server.annotations.values()
               if 'hotspot-run:tool1' in a['tags']]
    assert len(regions) == first_regions
    still_old = {a['_id'] for a in server.annotations.values()
                 if 'old tag' in a['tags']}
    # The member tag belongs to the tool (documented): a re-run removes the
    # previous run's member tag from every object carrying it, including one
    # tagged by hand with the same name.
    assert manual not in first_members
    assert still_old == set()
    new_members = {a['_id'] for a in server.annotations.values()
                   if 'new tag' in a['tags']}
    assert new_members == first_members - {manual}
    assert 'cell' in server.annotations[manual]['tags']
    assert len(server.map_items()) == 1


def test_create_regions_off_keeps_the_previous_regions(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    mine = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    run(make_params(Property='Blob metrics/Area', **{'Create regions': False}))
    assert mine in server.annotations


# --- 5, 8, 13. Proximity, locations, colonies ----------------------------------------

def test_proximity_regions_link_seeds_and_nearby_cells(server, run):
    seeds = [server.add_point(200 + dx, 200, ['duct']) for dx in (0, 10, 20)]
    near = server.add_point(240, 200, ['cell'])
    far = server.add_point(600, 600, ['cell'])
    run(make_params(Mode='Proximity to tag', **{'Seed tags': ['duct'],
                                                 'Radius (µm)': 50,
                                                 'Tag members': 'near duct'}))
    (region,) = [a for a in server.created if a['shape'] == 'polygon']
    assert 'within 50 µm of duct' in region['tags']
    children = {c['childId'] for c in server.connections}
    assert children == set(seeds) | {near}
    assert far not in children
    assert 'near duct' in server.annotations[near]['tags']
    assert server.map_items() == []


def test_proximity_with_no_seeds_fails_and_keeps_the_previous_run(server,
                                                                run):
    server.add_point(10, 10, ['cell'])
    mine = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    with pytest.raises(ValueError, match='seed'):
        run(make_params(Mode='Proximity to tag', **{'Seed tags': ['duct']}))
    assert server.created == [] and mine in server.annotations


def test_locations_never_share_a_region(server, run):
    for XY in (0, 1):
        for dx in (0, 10):
            server.add_point(200 + dx, 200, ['duct', 'cell'], XY=XY)
    run(make_params(Mode='Proximity to tag', **{'Seed tags': ['duct'],
                                                 'Radius (µm)': 30}))
    regions = [a for a in server.created if a['shape'] == 'polygon']
    assert sorted(r['location']['XY'] for r in regions) == [0, 1]
    for connection in server.connections:
        parent = server.annotations[connection['parentId']]
        child = server.annotations[connection['childId']]
        assert parent['location'] == child['location']


def test_colonies_when_seed_tags_equal_cell_tags(server, run):
    chain = [server.add_point(100 + 20 * i, 100, ['cell']) for i in range(6)]
    other = [server.add_point(100 + 20 * i, 500, ['cell']) for i in range(3)]
    lone = server.add_point(800, 800, ['cell'])
    run(make_params(Mode='Proximity to tag',
                    **{'Seed tags': ['cell'], 'Radius (µm)': 15,
                       'Min seed cells per region': 2}))
    regions = [a for a in server.created if a['shape'] == 'polygon']
    assert len(regions) == 2
    groups = {}
    for c in server.connections:
        groups.setdefault(c['parentId'], set()).add(c['childId'])
    assert sorted(map(sorted, groups.values())) == sorted(
        [sorted(chain), sorted(other)])
    assert lone not in {c['childId'] for c in server.connections}


def test_polygon_cells_use_their_centroid(server, run):
    # Seed at (400, 340), radius 55. The first square's edge is 50 away but
    # its centroid 60: not a member. The second's centroid is 52 away.
    edge_only = server.add_polygon(
        [(390, 390), (410, 390), (410, 410), (390, 410)], ['cell'])
    centroid_in = server.add_polygon(
        [(442, 330), (462, 330), (462, 350), (442, 350)], ['cell'])
    server.add_point(400, 340, ['duct'])
    run(make_params(Mode='Proximity to tag', **{'Seed tags': ['duct'],
                                                 'Radius (µm)': 55}))
    children = {c['childId'] for c in server.connections}
    assert centroid_in in children and edge_only not in children


def test_connections_off_creates_none(server, run):
    server.add_point(200, 200, ['duct'])
    server.add_point(220, 200, ['cell'])
    run(make_params(Mode='Proximity to tag',
                    **{'Seed tags': ['duct'],
                       'Connect members to region': False}))
    assert server.connections == []
    assert [a for a in server.created if a['shape'] == 'polygon']


def test_too_many_regions_fails_before_writing_anything(server, run,
                                                         monkeypatch):
    monkeypatch.setattr(entrypoint, 'MAX_REGIONS', 3)
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    old = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    with pytest.raises(ValueError, match='radius'):
        run(make_params(Property='Blob metrics/Area',
                        **{'Threshold type': 'Quantile bands (5)'}))
    assert old in server.annotations and server.created == []
    assert server.map_items() == []


def test_a_path_stopping_at_a_group_names_the_property_not_its_id(server,
                                                                   run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    with pytest.raises(ValueError) as info:
        run(make_params(Property='Blob metrics'))
    assert 'Blob metrics' in str(info.value)
    assert 'propBM' not in str(info.value)
    assert "'Area'" in str(info.value) and "'Perimeter'" in str(info.value)


def test_proximity_regions_stay_inside_the_image(server, run):
    server.add_point(3, 3, ['duct'])
    server.add_point(20, 20, ['cell'])
    run(make_params(Mode='Proximity to tag',
                    **{'Seed tags': ['duct'], 'Radius (µm)': 40}))
    (region,) = [a for a in server.created if a['shape'] == 'polygon']
    assert min(c['x'] for c in region['coordinates']) >= 0
    assert min(c['y'] for c in region['coordinates']) >= 0


# --- Review round 1 ------------------------------------------------------------

def test_warnings_send_their_detail_as_info_not_as_the_title(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    params = make_params(Property='Blob metrics/Area')
    params['scales'] = {}
    messages = run(params)
    assert messages['warning']
    assert set(messages['titles']) == {'Warning'}
    assert all(info for _, info in messages['warning'])


@pytest.mark.parametrize('tag', ['CD4+ T', 'T&B', 'cluster #1', '50%'])
def test_tags_with_url_characters_find_their_cells(server, run, tag):
    seeds = [server.add_point(200 + dx, 200, [tag]) for dx in (0, 10)]
    run(make_params(Mode='Proximity to tag',
                    **{'Cell tags': [tag], 'Seed tags': [tag],
                       'Radius (µm)': 30, 'Tag members': f'{tag} near'}))
    assert {c['childId'] for c in server.connections} == set(seeds)
    # ... and a re-run finds the previous member tag to remove it.
    run(make_params(Mode='Proximity to tag',
                    **{'Cell tags': [tag], 'Seed tags': [tag],
                       'Radius (µm)': 30, 'Tag members': 'renamed'}))
    assert not any(f'{tag} near' in a['tags']
                   for a in server.annotations.values())


def test_a_rerun_does_not_take_its_own_regions_as_cells(server, run):
    # The tool's output tag is also its cell tag: on a re-run, the previous
    # regions carry 'cell' and must not be read as cells or seeds.
    seeds = [server.add_point(200 + dx, 200, ['cell']) for dx in (0, 10, 20)]
    params = make_params(Mode='Proximity to tag', tags=('cell',),
                         **{'Seed tags': ['cell'], 'Radius (µm)': 30})
    run(params)
    run(params)
    regions = [a for a in server.annotations.values()
               if 'hotspot-run:tool1' in a['tags']]
    assert len(regions) == 1
    region_ids = {a['_id'] for a in server.created}
    assert {c['childId'] for c in server.connections
            if c['parentId'] == regions[0]['_id']} == set(seeds)
    assert not region_ids & {c['childId'] for c in server.connections}


def test_a_misspelled_sub_key_fails_and_lists_the_sub_keys(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    with pytest.raises(ValueError) as error:
        run(make_params(Property='Blob metrics/Aera'))
    assert "'Area'" in str(error.value) and "'Perimeter'" in str(error.value)
    assert server.created == [] and server.map_items() == []


@pytest.mark.parametrize('overrides', [
    {'Mode': 'Proximity to tag', 'Seed tags': ['duct'],
     'Create regions': False},
    {'Create regions': False, 'Save map layer': False, 'Statistic': 'Density'},
])
def test_settings_that_write_nothing_are_rejected(server, run, overrides):
    server.add_point(10, 10, ['cell'])
    server.add_point(10, 10, ['duct'])
    with pytest.raises(ValueError, match='nothing'):
        run(make_params(**overrides))


def test_a_failed_map_upload_keeps_the_previous_map(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    server.items['old'] = {'_id': 'old', 'name': 'hotspot_map_tool1.npz',
                           'meta': {'nimbusScalarMap': {'toolId': 'tool1'}}}
    server.fail_upload = True
    with pytest.raises(RuntimeError):
        run(make_params(Property='Blob metrics/Area',
                        **{'Create regions': False}))
    assert 'old' in server.items


def test_a_failed_region_write_keeps_the_previous_regions(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    mine = server.add_polygon([(0, 0), (5, 0), (5, 5)], ['hotspot-run:tool1'])
    server.fail_create = True
    with pytest.raises(RuntimeError):
        run(make_params(Property='Blob metrics/Area'))
    assert mine in server.annotations


def test_a_view_naming_a_deleted_configuration_is_skipped(server, run):
    rng = np.random.default_rng(0)
    blob_field(server, rng)
    server.add_property('propBM', 'Blob metrics')
    server.stale_views.append('deletedcfg')
    messages = run(make_params(Property='Blob metrics/Area'))
    assert messages['error'] == [] and server.created


def test_tied_values_warn_with_the_requested_and_selected_share(server, run):
    # Fraction above cutoff with positive cells in one corner only: most of
    # the tissue is exactly 0, so "bottom 20%" selects far more.
    for x in range(5, 1000, 10):
        for y in range(5, 1000, 10):
            positive = x < 200 and y < 200
            server.add_point(x, y, ['cell'],
                             values={'propBM': {'Area': 5.0 if positive
                                                else 0.0}})
    server.add_property('propBM', 'Blob metrics')
    messages = run(make_params(Property='Blob metrics/Area',
                               Statistic='Fraction above cutoff', Cutoff=1,
                               **{'Threshold type': 'Bottom percent of tissue',
                                  'Threshold': 20}))
    assert any('tie' in (m + (info or '')).lower() and '20%' in (info or '')
               for m, info in messages['warning'])

