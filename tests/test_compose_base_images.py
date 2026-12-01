"""Every compose service's `depends_on` names exactly the base images its
Dockerfile is built `FROM` (issue #185).

The base images (`worker-base`, `image-processing-base`, `test-worker-base`)
are compose services of their own. A one-off build of a single worker builds
only the bases that worker declares, so a missing base breaks that build and
an extra one costs a needless base build (image-processing-base alone is
~20-30 min of conda solving). The check reads the production Dockerfile: a
templated path such as `${DOCKERFILE:-Dockerfile}` resolves to its default,
because the Dockerfile_M1 variants are only built by build_workers.sh, which
builds every base first.
"""
import os
import re

import pytest
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPOSE_FILE = os.path.join(REPO, 'docker-compose.yml')

_TEMPLATE = re.compile(r'\$\{[A-Za-z_][A-Za-z0-9_]*:-([^}]*)\}')
_FROM = re.compile(r'^\s*FROM\s+(?:--\S+\s+)*(\S+)', re.IGNORECASE | re.MULTILINE)


def image_ref(ref):
    """`name` and `name:latest` are the same image; a digest is kept as is."""
    if '@' in ref:
        return ref
    last = ref.rsplit('/', 1)[-1]
    return ref if ':' in last else f'{ref}:latest'


def dockerfile_path(service, base_dir):
    """The production Dockerfile of a compose service, or None if it has no
    build. `${VAR:-default}` resolves to its default."""
    build = service.get('build')
    if build is None:
        return None
    if isinstance(build, str):
        build = {'context': build}
    context = os.path.join(base_dir, build.get('context', '.'))
    dockerfile = _TEMPLATE.sub(lambda m: m.group(1),
                               build.get('dockerfile', 'Dockerfile'))
    return os.path.normpath(os.path.join(context, dockerfile))


def from_images(dockerfile_text):
    """Every image a Dockerfile builds FROM, in any stage."""
    return {image_ref(ref) for ref in _FROM.findall(dockerfile_text)}


def depends_on(service):
    deps = service.get('depends_on') or []
    return set(deps if isinstance(deps, list) else deps)


def base_dependency_mismatches(services, base_dir, read=None):
    """{service: (declared bases, bases its Dockerfile uses)} wherever they
    differ. A base is a service whose image is `nimbusimage/...`."""
    read = read or (lambda path: open(path).read())
    bases = {image_ref(s['image']): name for name, s in services.items()
             if s.get('image', '').startswith('nimbusimage/')}
    mismatches = {}
    for name, service in services.items():
        path = dockerfile_path(service, base_dir)
        if path is None or name in bases.values():
            continue
        used = {bases[ref] for ref in from_images(read(path)) if ref in bases}
        declared = depends_on(service) & set(bases.values())
        if used != declared:
            mismatches[name] = (sorted(declared), sorted(used))
    return mismatches


# --- The check on this repository ---------------------------------------------

def test_compose_depends_on_matches_each_dockerfiles_base_images():
    services = yaml.safe_load(open(COMPOSE_FILE))['services']
    mismatches = base_dependency_mismatches(services, REPO)
    assert not mismatches, (
        'docker-compose.yml depends_on must list exactly the nimbusimage base '
        'images each Dockerfile is built FROM. {service: (depends_on, FROM)}: '
        f'{mismatches}')


def test_every_built_service_has_a_dockerfile():
    services = yaml.safe_load(open(COMPOSE_FILE))['services']
    missing = [name for name, s in services.items()
               if (p := dockerfile_path(s, REPO)) and not os.path.exists(p)]
    assert not missing


# --- The helpers, on made-up files --------------------------------------------

BASES = {
    'worker-base': {'image': 'nimbusimage/worker-base:latest',
                    'build': {'dockerfile': 'base/Dockerfile.wb'}},
    'image-processing-base': {'image': 'nimbusimage/image-processing-base',
                              'build': {'dockerfile': 'base/Dockerfile.ipb'}},
}


def check(service, files):
    services = dict(BASES, svc=dict(service, image='annotations/svc:latest'))
    return base_dependency_mismatches(services, '/repo',
                                      read=lambda p: files[p])


def test_a_matching_service_passes():
    assert check({'build': {'dockerfile': 'w/Dockerfile'},
                  'depends_on': ['worker-base']},
                 {'/repo/w/Dockerfile': 'FROM nimbusimage/worker-base:latest\n'}) == {}


def test_a_missing_base_is_reported():
    assert check({'build': {'dockerfile': 'w/Dockerfile'}},
                 {'/repo/w/Dockerfile': 'FROM nimbusimage/worker-base\n'}) == {
        'svc': ([], ['worker-base'])}


def test_an_unused_base_is_reported():
    assert check({'build': {'dockerfile': 'w/Dockerfile'},
                  'depends_on': ['image-processing-base']},
                 {'/repo/w/Dockerfile': 'FROM nvidia/cuda:12.1.0 AS base\n'
                                        'FROM base AS build\n'}) == {
        'svc': (['image-processing-base'], [])}


def test_a_templated_dockerfile_resolves_to_its_default():
    files = {'/repo/w/Dockerfile': 'FROM ubuntu:jammy\n',
             '/repo/w/Dockerfile_M1': 'FROM nimbusimage/worker-base\n'}
    assert check({'build': {'dockerfile': './w/${DOCKERFILE:-Dockerfile}'}},
                 files) == {}


@pytest.mark.parametrize('line', [
    'FROM nimbusimage/worker-base:latest AS base',
    'from nimbusimage/worker-base',
    'FROM --platform=linux/amd64 nimbusimage/worker-base:latest',
    '  FROM nimbusimage/worker-base:latest',
])
def test_from_lines_in_any_form_are_read(line):
    assert from_images(f'ARG X=1\n{line}\nRUN true\n') == {
        'nimbusimage/worker-base:latest'}


def test_a_later_stage_counts_and_dependencies_on_other_services_are_ignored():
    text = ('FROM nvidia/cuda:12 AS build\n'
            'FROM nimbusimage/image-processing-base:latest\n')
    assert check({'build': {'dockerfile': 'w/Dockerfile'},
                  'depends_on': ['image-processing-base', 'some_worker']},
                 {'/repo/w/Dockerfile': text}) == {}


def test_a_comment_mentioning_from_is_not_a_from_line():
    assert from_images('# FROM nimbusimage/worker-base\nFROM ubuntu\n') == {
        'ubuntu:latest'}


def test_a_registry_port_is_not_a_tag():
    assert image_ref('localhost:5000/img') == 'localhost:5000/img:latest'
