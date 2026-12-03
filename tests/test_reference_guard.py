from types import SimpleNamespace

import pytest

from aaaaaa.reference_guard import suspend_reference_modes


ENGINES = [
    ("anima", "Anima", "anima_do_reference", True, False),
    ("krea", "Krea2", "krea2_do_reference", True, False),
    ("moss_image", "MOSSImage", "moss_do_reference", "Enable", "Disable"),
]


@pytest.mark.parametrize("module, name, key, enabled, disabled", ENGINES)
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_restore_on_error(module, name, key, enabled, disabled, error):
    model = type(name, (), {"__module__": "backend.diffusion_engine." + module})()
    opts = SimpleNamespace(data={key: enabled})
    overrides = {key: enabled}
    with pytest.raises(error):
        with suspend_reference_modes(opts, model, override_settings=overrides) as changed:
            assert changed
            assert opts.data[key] == disabled
            assert overrides[key] == disabled
            raise error("test")
    assert opts.data == {key: enabled}
    assert overrides == {key: enabled}


@pytest.mark.parametrize("module, name, key, enabled, disabled", ENGINES)
def test_missing_key_and_nested_scope(module, name, key, enabled, disabled):
    model = type(name, (), {"__module__": "backend.diffusion_engine." + module})()
    opts = SimpleNamespace(data={}, **{key: enabled})
    with suspend_reference_modes(opts, model) as changed:
        assert changed
        assert opts.data[key] == disabled
        with suspend_reference_modes(opts, model) as inner:
            assert not inner
        assert opts.data[key] == disabled
    assert opts.data == {}


def test_checkpoint_override():
    opts = SimpleNamespace(data={key: enabled for _, _, key, enabled, _ in ENGINES})
    before = opts.data.copy()
    with suspend_reference_modes(
        opts, object(), override_settings={"sd_model_checkpoint": "other"}
    ) as changed:
        assert len(changed) == 3
        assert all(opts.data[key] == disabled for _, _, key, _, disabled in ENGINES)
    assert opts.data == before


@pytest.mark.parametrize("module, name", [("qwen_image", "QwenImage"), ("flux2", "Klein"), ("other", "Other")])
def test_unaffected_engines(module, name):
    model = type(name, (), {"__module__": "backend.diffusion_engine." + module})()
    opts = SimpleNamespace(data={key: enabled for _, _, key, enabled, _ in ENGINES})
    before = opts.data.copy()
    with suspend_reference_modes(opts, model) as changed:
        assert not changed
        assert opts.data == before
    assert opts.data == before
