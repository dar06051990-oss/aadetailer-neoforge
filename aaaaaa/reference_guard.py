"""Temporarily select ordinary inpainting for ADetailer in Forge Neo."""
from contextlib import contextmanager

_MISSING = object()
_ENGINES = {
    ('backend.diffusion_engine.anima', 'Anima'): ('anima_do_reference', False, 'ANIMA'),
    ('backend.diffusion_engine.krea', 'Krea2'): ('krea2_do_reference', False, 'Krea 2'),
    ('backend.diffusion_engine.moss_image', 'MOSSImage'): ('moss_do_reference', 'Disable', 'MOSS Image'),
}


def _targets(model, checkpoint_override):
    if checkpoint_override:
        return tuple(_ENGINES.values())
    for cls in type(model).__mro__:
        entry = _ENGINES.get((cls.__module__, cls.__name__))
        if entry is not None:
            return (entry,)
    return ()


@contextmanager
def suspend_reference_modes(opts, model, *, override_settings=None):
    """Suppress known reference options in memory; restore on all exit paths.

    No opts setters, callbacks, or disk writes. ADetailer already uses an
    independent inpaint conditioning cache. Qwen 2.1, Klein, and unknown engines are untouched.
    """
    data = getattr(opts, 'data', None)
    overrides = override_settings if isinstance(override_settings, dict) else {}
    if not isinstance(data, dict):
        yield ()
        return
    saved = []
    labels = []
    try:
        for key, disabled, label in _targets(model, bool(overrides.get('sd_model_checkpoint'))):
            original = data.get(key, _MISSING)
            current = getattr(opts, key, _MISSING) if original is _MISSING else original
            override = overrides.get(key, _MISSING)
            if current is _MISSING and override is _MISSING:
                continue
            changed = False
            if current is not _MISSING and current != disabled:
                saved.append((data, key, original))
                data[key] = disabled
                changed = True
            # An explicit inner-job override otherwise takes precedence.
            if override is not _MISSING and override != disabled:
                saved.append((overrides, key, override))
                overrides[key] = disabled
                changed = True
            if changed:
                labels.append(label)
        yield tuple(labels)
    finally:
        for mapping, key, original in reversed(saved):
            if original is _MISSING:
                mapping.pop(key, None)
            else:
                mapping[key] = original
