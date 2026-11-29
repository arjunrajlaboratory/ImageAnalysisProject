"""Make the worker modules importable in the Docker test image and locally.

In the test image the worker files sit at ``/`` and the tests at ``/tests``.
Run locally, they sit one directory up. ``annotation_client`` is installed in
the image but not in a plain venv, so a stand-in is registered when it is
missing; every test that touches the client patches the names it uses.
"""
import os
import sys
import types
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.dirname(HERE), '/'):
    if path not in sys.path:
        sys.path.insert(0, path)

try:  # pragma: no cover - depends on the environment
    import annotation_client  # noqa: F401
except ImportError:  # pragma: no cover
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
