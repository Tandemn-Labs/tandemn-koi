from types import SimpleNamespace

import pytest
from src.system.infra.metrics.base import load_plugins


@pytest.mark.parametrize("kind,name", [("runtime", "vllm"), ("engine", "")])
def test_plugin_loading_rejects_invalid_registrations(kind, name):
    with pytest.raises(ValueError, match="metric adapters require"):
        load_plugins([SimpleNamespace(kind=kind, name=name)])


def test_plugin_loading_rejects_duplicate_sources():
    adapter = SimpleNamespace(kind="engine", name="vllm")
    with pytest.raises(ValueError, match="duplicate metric adapter"):
        load_plugins([adapter, adapter])
