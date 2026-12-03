@echo off
setlocal
cd /d "%~dp0"
set "AD_PATCH_SELF=%~f0"
if not exist "scripts\!adetailer.py" (
    echo Put this BAT inside aadetailer-neoforge and close Forge first.
    pause
    exit /b 1
)
set "PYEXE=..\..\venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
"%PYEXE%" -c "import os,pathlib; p=pathlib.Path(os.environ['AD_PATCH_SELF']); s=p.read_text(encoding='utf-8').split('\n# PYTHON_PAYLOAD\n',1)[1]; exec(compile(s,str(p),'exec'),{'__name__':'__main__'})"
if errorlevel 1 (
    echo Patch failed. Read the error above.
    pause
    exit /b 1
)
pause
exit /b 0
# PYTHON_PAYLOAD
from pathlib import Path
import datetime
import shutil
import sys

ROOT = Path.cwd()
SCRIPT = ROOT / 'scripts' / '!adetailer.py'
HELPER = ROOT / 'aaaaaa' / 'reference_guard.py'
OLD_IMPORT = 'from aaaaaa.anima_reference import suspend_anima_reference'
NEW_IMPORT = 'from aaaaaa.reference_guard import suspend_reference_modes'
OLD = '''                # ADetailer needs ordinary inpaint, not ANIMA Edit. Its
                # reference path can concatenate latents of different sizes.
                with suspend_anima_reference(
                    opts,
                    p2.sd_model,
                    checkpoint_override=bool(p2.override_settings.get("sd_model_checkpoint")),
                ) as reference_suspended:
                    if reference_suspended:
                        print("[-] ADetailer: ANIMA Reference temporarily disabled for inpaint")
                    processed = process_images(p2)'''
NEW = '''                # ADetailer requires normal inpainting, not reference editing.
                with suspend_reference_modes(
                    opts, p2.sd_model, override_settings=p2.override_settings,
                ) as reference_suspended:
                    if reference_suspended:
                        print("[-] ADetailer: Reference temporarily disabled for inpaint: "
                              + ", ".join(reference_suspended))
                    processed = process_images(p2)'''


def install(helper_source):
    if not SCRIPT.is_file() or not (ROOT / 'aaaaaa' / 'anima_reference.py').is_file():
        raise RuntimeError('Run this patch inside aadetailer-neoforge (ANIMA fix required).')
    raw = SCRIPT.read_bytes()
    src = raw.decode('utf-8-sig')
    normalized = src.replace('\r\n', '\n')
    if normalized.count(NEW_IMPORT) == 1 and normalized.count(NEW) == 1:
        patched = normalized
    else:
        if normalized.count(OLD_IMPORT) != 1 or normalized.count(OLD) != 1:
            raise RuntimeError('Unknown ADetailer source version. No files changed.')
        patched = normalized.replace(OLD_IMPORT, NEW_IMPORT).replace(OLD, NEW)
    compile(patched, str(SCRIPT), 'exec')
    compile(helper_source, str(HELPER), 'exec')
    backup = ROOT / ('reference_guard_backup_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    (backup / 'scripts').mkdir(parents=True)
    (backup / 'aaaaaa').mkdir()
    shutil.copy2(SCRIPT, backup / 'scripts' / SCRIPT.name)
    existed = HELPER.exists()
    if existed:
        shutil.copy2(HELPER, backup / 'aaaaaa' / HELPER.name)
    try:
        HELPER.write_text(helper_source, encoding='utf-8', newline='\n')
        if b'\r\n' in raw:
            patched = patched.replace('\n', '\r\n')
        SCRIPT.write_bytes(patched.encode('utf-8-sig' if raw.startswith(b'\xef\xbb\xbf') else 'utf-8'))
    except BaseException:
        shutil.copy2(backup / 'scripts' / SCRIPT.name, SCRIPT)
        if existed:
            shutil.copy2(backup / 'aaaaaa' / HELPER.name, HELPER)
        elif HELPER.exists():
            HELPER.unlink()
        raise
    print('Patch installed. Backup: ' + str(backup))
    print('Supported: ANIMA, Krea 2, MOSS Image. Qwen 2.1 and Klein unchanged.')
    print('Restart Forge completely.')

if __name__ == "__main__":
    install('"""Temporarily select ordinary inpainting for ADetailer in Forge Neo."""\nfrom contextlib import contextmanager\n\n_MISSING = object()\n_ENGINES = {\n    (\'backend.diffusion_engine.anima\', \'Anima\'): (\'anima_do_reference\', False, \'ANIMA\'),\n    (\'backend.diffusion_engine.krea\', \'Krea2\'): (\'krea2_do_reference\', False, \'Krea 2\'),\n    (\'backend.diffusion_engine.moss_image\', \'MOSSImage\'): (\'moss_do_reference\', \'Disable\', \'MOSS Image\'),\n}\n\n\ndef _targets(model, checkpoint_override):\n    if checkpoint_override:\n        return tuple(_ENGINES.values())\n    for cls in type(model).__mro__:\n        entry = _ENGINES.get((cls.__module__, cls.__name__))\n        if entry is not None:\n            return (entry,)\n    return ()\n\n\n@contextmanager\ndef suspend_reference_modes(opts, model, *, override_settings=None):\n    """Suppress known reference options in memory; restore on all exit paths.\n\n    No opts setters, callbacks, or disk writes. ADetailer already uses an\n    independent inpaint conditioning cache. Qwen 2.1, Klein, and unknown engines are untouched.\n    """\n    data = getattr(opts, \'data\', None)\n    overrides = override_settings if isinstance(override_settings, dict) else {}\n    if not isinstance(data, dict):\n        yield ()\n        return\n    saved = []\n    labels = []\n    try:\n        for key, disabled, label in _targets(model, bool(overrides.get(\'sd_model_checkpoint\'))):\n            original = data.get(key, _MISSING)\n            current = getattr(opts, key, _MISSING) if original is _MISSING else original\n            override = overrides.get(key, _MISSING)\n            if current is _MISSING and override is _MISSING:\n                continue\n            changed = False\n            if current is not _MISSING and current != disabled:\n                saved.append((data, key, original))\n                data[key] = disabled\n                changed = True\n            # An explicit inner-job override otherwise takes precedence.\n            if override is not _MISSING and override != disabled:\n                saved.append((overrides, key, override))\n                overrides[key] = disabled\n                changed = True\n            if changed:\n                labels.append(label)\n        yield tuple(labels)\n    finally:\n        for mapping, key, original in reversed(saved):\n            if original is _MISSING:\n                mapping.pop(key, None)\n            else:\n                mapping[key] = original\n')
