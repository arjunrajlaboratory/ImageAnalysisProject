"""Make the worker modules importable in the Docker test image and locally.

In the test image the worker files sit at ``/`` and the tests at ``/tests``.
Run locally, they sit one directory up. ``annotation_client`` and
``girder_client`` are installed in the image, and there the tests always use
the real packages: a broken install must fail the suite, not be stubbed. In a
plain local venv they are missing, so stand-ins are registered; every test
that touches the clients patches the names it uses.
"""
import os
import sys
import types
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
IN_IMAGE = os.path.exists('/entrypoint.py')
for path in (os.path.dirname(HERE), '/'):
    if path not in sys.path:
        sys.path.insert(0, path)


def _stub_girder_client():
    module = types.ModuleType('girder_client')

    class HttpError(Exception):
        def __init__(self, status, text, url, method, response=None):
            super().__init__(f'HTTP {status}: {text} ({method} {url})')
            self.status, self.responseText = status, text
            self.url, self.method, self.response = url, method, response

    module.HttpError = HttpError
    sys.modules['girder_client'] = module


def _stub_annotation_client():
    package = types.ModuleType('annotation_client')
    package.__path__ = []
    sys.modules['annotation_client'] = package
    for name in ('workers', 'annotations', 'tiles'):
        module = types.ModuleType(f'annotation_client.{name}')
        module.UPennContrastWorkerPreviewClient = MagicMock()
        module.UPennContrastWorkerClient = MagicMock()
        module.UPennContrastAnnotationClient = MagicMock()
        module.UPennContrastDataset = MagicMock()
        sys.modules[f'annotation_client.{name}'] = module
        setattr(package, name, module)
    utils = types.ModuleType('annotation_client.utils')
    utils.sendProgress = MagicMock()
    utils.sendWarning = MagicMock()
    utils.sendError = MagicMock()
    sys.modules['annotation_client.utils'] = utils
    package.utils = utils


if not IN_IMAGE:  # pragma: no cover - depends on the environment
    try:
        import girder_client  # noqa: F401
    except ImportError:
        _stub_girder_client()
    try:
        import annotation_client  # noqa: F401
    except ImportError:
        _stub_annotation_client()
