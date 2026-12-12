"""Speech for clients outside the page: one line, in a preset voice or in the voice of a recording.

The page's own voice change is bound to an editing project, a revision and a selection; a client that has no project
(such as Reveric) cannot use it. This route takes the text, a preset or a reference recording, and gives back where the
line was made. `dubbing` does the work; this module shapes the request, picks the backend and keeps the folder to itself.

Nothing here shares anything with a page run: the folder is `freevideo-speech`, its window is its own, and a client that
has taken its file away says so. The page's eight runs and its own folder stay as they were.
"""
import importlib
import json
import re
import shutil
import time
from pathlib import Path

from .jobs import JobError
from ..dubbing import backends
from ..dubbing.service import SPEECH_KEPT_RUNS, SPEECH_OUTPUT

DAY = 24 * 3600.
MAX_FOLDER_BYTES = 2 * 1024 ** 3
MAX_FOLDERS = SPEECH_KEPT_RUNS
JOB_ID = re.compile(r'j[0-9a-f]{12}')
URL = '/freevideo/agent/v1/media/input/%s/file'
EMOTIONS = ('happy', 'angry', 'sad', 'fear', 'disgust', 'melancholic', 'surprised', 'calm')
# A performance the words themselves ask for: the router takes these to IndexTTS where that backend is installed.
STRONG_WORDS = (
    '哭', '哽咽', '抽泣', '嘶吼', '咆哮', '尖叫', '颤抖', '冷笑', '咬牙', '破音', '崩溃', '哀求', '呢喃', '怒吼',
    'cry', 'sob', 'scream', 'shout', 'yell', 'whisper', 'tremble', 'break down', 'hysterical', 'furious',
)
UNITS_PER_SECOND = dict(zh=4.5, en=2.8)
DUB_CODES = {
    'out_of_memory': 'out_of_memory', 'model_missing': 'voice_model_missing', 'invalid_request': 'invalid_request',
    'disk_space': 'storage_unavailable', 'reference_text_required': 'reference_text_required',
    'reference_short': 'reference_short', 'no_audio': 'unsupported_media', 'unsupported_media': 'unsupported_media',
    'busy': 'busy', 'timeout': 'voice_failed', 'worker_exit': 'voice_failed', 'dub_failed': 'voice_failed',
}


def folder_root(input_root):
    return Path(input_root) / SPEECH_OUTPUT


def manifest(root=None):
    """The preset voices that came with the dubbing pack; empty when the pack carries none."""
    from ..dubbing import pack
    try:
        path = pack.directory(root) / 'voices' / 'manifest.json'
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    voices = value.get('voices') if isinstance(value, dict) else None
    if not isinstance(voices, list):
        return []
    rows = []
    for row in voices:
        if not isinstance(row, dict):
            continue
        name, file = row.get('id'), row.get('file')
        if not isinstance(name, str) or not isinstance(file, str) or not file or not (pack.directory(root) / 'voices' / file).is_file():
            continue
        rows.append(dict(id=name, file=file, text=str(row.get('text') or ''), language=str(row.get('language') or ''),
                         gender=str(row.get('gender') or ''), name=row.get('name') or {},
                         license=row.get('license'), source=row.get('source')))
    return rows


def preset(name, root=None):
    """One preset voice from the pack: (absolute wav, its transcript), or None when the pack has no such voice."""
    from ..dubbing import pack
    for row in manifest(root):
        if row['id'] == name:
            return dict(path=str(pack.directory(root) / 'voices' / row['file']), text=row['text'],
                        language=row['language'], id=name)
    return None


def _backend(name):
    """A registered backend's own declarations, without building it (building loads weights)."""
    module, _, attribute = backends.REGISTRY[name].partition(':')
    # The registry names modules by their path in the engine package. ComfyUI loads the engine as a part of its own
    # node package, so that absolute path does not import there: resolve it inside the package the registry came from,
    # and keep the absolute path for a checkout that carries the engine on `sys.path` itself.
    try:
        found = importlib.import_module('.' + module.rsplit('.', 1)[-1], package=backends.__package__)
    except (ImportError, TypeError, ValueError):
        found = importlib.import_module(module)
    factory = getattr(found, attribute)
    return dict(name=name, sample_rate=factory.sample_rate, languages=list(factory.languages),
                supports_instruction=bool(factory.supports_instruction),
                supports_emotion=bool(getattr(factory, 'supports_emotion', False)),
                needs_reference_text=bool(factory.needs_reference_text))


def backends_view():
    rows = []
    for name in backends.names():
        try:
            rows.append(_backend(name))
        except (ImportError, AttributeError, KeyError):
            continue
    return rows


def _speaks(language, name):
    """Whether the named backend speaks this language; `auto` is taken as any of them."""
    code = (language or 'auto').strip().lower()
    if not code or code == 'auto' or len(code) > 3:
        return True
    languages = next((row['languages'] for row in backends_view() if row['name'] == name), ())
    return code[:2] in languages


def route(text, language='auto', emotion=None):
    """(backend to ask for, why). A performance the words or the emotion ask for goes to IndexTTS where it is
    installed and speaks the language; everything else stays with the pack's default backend."""
    if 'index-tts-2.5' not in backends.names():
        return None, 'default'
    weight = (emotion or {}).get('weight')
    strong = any(word in text.lower() for word in STRONG_WORDS)
    wanted = None
    if isinstance(weight, (int, float)) and not isinstance(weight, bool) and weight >= .7:
        wanted = 'emotion'
    elif strong and _speaks(language, 'index-tts-2.5'):
        wanted = 'keyword'
    if wanted and _speaks(language, 'index-tts-2.5'):
        return 'index-tts-2.5', wanted
    return None, 'language' if wanted else 'default'


def _units(text):
    from .voice import units
    return max(1, units(text))


def _guess(text, language):
    """A length to record when the client gave none: the model's own pace is used, so this only feeds the record."""
    code = (language or 'auto').strip().lower()[:2]
    rate = UNITS_PER_SECOND.get(code) or (UNITS_PER_SECOND['zh'] if re.search(r'[\u3040-\u9fff\uac00-\ud7af]', text) else UNITS_PER_SECOND['en'])
    return round(min(120., max(.5, _units(text) / rate)), 3)


def _instruction(spec):
    """What the line should sound like, in one instruction: the client's words, then the emotion it named."""
    parts = []
    words = (spec.get('instruction') or '').strip()
    if words:
        parts.append(words)
    emotion = spec.get('emotion') or {}
    name = str(emotion.get('name') or '').strip().lower()
    if name in EMOTIONS:
        weight = emotion.get('weight')
        level = '' if weight is None else '（强度 %.1f）' % float(weight)
        parts.append('情绪：%s%s。' % (name, level))
    return ' '.join(parts)[:200] or None


def _voice(port, voice):
    """(reference path, its transcript, preset id or None) of the voice this line takes."""
    preset_name = str((voice or {}).get('preset') or '').strip()
    reference = (voice or {}).get('reference') or {}
    if preset_name:
        found = preset(preset_name)
        if found is None:
            raise JobError('preset_unknown', 'No preset voice %r is in this pack' % preset_name, voice=preset_name)
        return Path(found['path']), found['text'], preset_name
    name = str(reference.get('file') or '').strip()
    if not name:
        raise JobError('invalid_request', 'A preset voice or a reference recording is required')
    try:
        path = port.input_path(name)
    except (OSError, ValueError):
        raise JobError('missing_media', 'The reference recording is not in this machine\'s input folder', file=name) from None
    if not path.is_file():
        raise JobError('missing_media', 'The reference recording is not on this machine', file=name)
    return path, str(reference.get('text') or '').strip(), None


def _size(folder):
    total = 0
    for item in folder.rglob('*'):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def reclaim(input_root, now=None):
    """Hold the speech folder down: at most MAX_FOLDERS runs, MAX_FOLDER_BYTES in all, none older than a day."""
    base = folder_root(input_root)
    try:
        runs = [(path, path.stat()) for path in base.iterdir() if path.is_dir() and not path.is_symlink()]
    except OSError:
        return 0
    now = time.time() if now is None else now
    runs.sort(key=lambda item: item[1].st_mtime)
    total = sum(_size(path) for path, _ in runs)
    removed = 0
    for path, info in list(runs):
        if not (len(runs) > MAX_FOLDERS or total > MAX_FOLDER_BYTES or (now - info.st_mtime) > DAY):
            break
        size = _size(path)
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            runs.remove((path, info))
            total -= size
            removed += 1
    return removed


def remove(input_root, job):
    """Forget one job's folder: the client has taken its file away. True when nothing is left there."""
    if not isinstance(job, str) or not JOB_ID.fullmatch(job):
        return False
    path = folder_root(input_root) / job
    if not path.is_dir():
        return True
    if path.is_symlink():
        return False
    shutil.rmtree(path, ignore_errors=True)
    return not path.exists()


def state(port):
    """What `/capabilities` says about speech: whether the model is here, what is left to download, and the voices."""
    service = getattr(port.server, '_freevideo_dubbing', None)
    answer = dict(ready=False, bytes=0, backends=backends_view(), presets=[
        dict(id=row['id'], language=row['language'], gender=row['gender'], name=row['name']) for row in manifest()])
    if service is None:
        return answer
    try:
        info = service.info(wait=False)
    except (OSError, ValueError):
        return answer
    answer['ready'] = bool(info.get('speech_ready', info.get('ready')))
    answer['bytes'] = int(info.get('bytes') or 0)
    return answer


def _heard(path, language, row):
    """What the reference recording says, for a backend that needs a transcript of it.

    The dubbing model takes a transcript with its reference; a client that uploads a recording usually has none, so the
    local recogniser writes it. A missing recogniser is said plainly instead of failing the line as a generic error."""
    import numpy as np
    from .. import subtitle_ears
    from .. import subtitle_sherpa  # noqa: F401 - registers the recogniser
    try:
        engine = subtitle_ears.engine_for('transcribe')
    except subtitle_ears.EarsError as error:
        raise JobError('no_speech_model', 'No speech model is installed on this machine') from error
    _phase(row, 'recognizing', fraction=0.)
    try:
        whole = subtitle_ears.decode_mono(path, cancelled=lambda: bool(row.get('_cancel')))
        rate = subtitle_ears.RATE
        audio = np.ascontiguousarray(whole[:int(backends.MAX_REFERENCE_SECONDS * rate)])
        heard = engine.transcribe(audio, language,
                                  lambda fraction: _phase(row, 'recognizing', fraction=round(float(fraction), 3)),
                                  lambda: bool(row.get('_cancel')))
    except subtitle_ears.Cancelled as error:
        raise JobError('cancelled', 'Cancelled') from error
    except subtitle_ears.EarsError as error:
        raise JobError('no_speech', 'The reference recording could not be recognised (%s)' % error.reason) from error
    text = ' '.join(str(line.get('text') or '').strip() for line in (heard.get('lines') or [])).strip()
    if not text:
        raise JobError('no_speech', 'No speech was found in the reference recording')
    return text


def _cancelled(row):
    if row.get('_cancel'):
        raise JobError('cancelled', 'Cancelled')


def _phase(row, name, **detail):
    row['_phase'] = name
    row['_detail'] = json.dumps(detail) if detail else None


def run_speech(jobs, row, poll=.25):
    """One line, made by the same dubbing service the page uses, in the speech route's own folder.

    The client takes the file from `result.audio.url` and then says so (`DELETE /speech/{job}`), so a run folder lives
    from the moment it is made until the client has it, and no longer than a day in any case."""
    port = jobs.port
    service = getattr(port.server, '_freevideo_dubbing', None)
    if service is None:
        raise JobError('voice_model_missing', 'The dubbing model is not available on this machine')
    spec = row['spec']
    text = str(spec.get('text') or '').strip()
    if not text:
        raise JobError('invalid_request', 'There is nothing to say')
    language = spec.get('language') or 'auto'
    path, transcript, preset_name = _voice(port, spec.get('voice'))
    if not transcript and any(item['needs_reference_text'] for item in backends_view()):
        # No transcript came with the recording: the local recogniser writes one, as the page's voice change does.
        transcript = _heard(path, language, row)
    seconds = spec.get('seconds')
    line = dict(id='speech', text=text, seconds=round(float(seconds), 3) if seconds else _guess(text, language))
    if not seconds:
        # No length was asked for: the model's own pace, never a stretch to a number nobody gave.
        line['natural'] = True
    instruction = _instruction(spec)
    if instruction:
        line['instruction'] = instruction
    wanted = str(spec.get('backend') or 'auto')
    if wanted == 'auto':
        name, routed_by = route(text, language, spec.get('emotion'))
    elif wanted in backends.names():
        name, routed_by = wanted, 'explicit'
    else:
        raise JobError('invalid_request', 'The backend %r is not installed on this machine' % wanted, backend=wanted)
    value = dict(lines=[line], reference=dict(file=str(path), text=transcript, start=0.), seed=spec.get('seed'))
    if name:
        value['backend'] = name
    reclaim(port.input_root)
    waits, began = 0, None
    while True:
        _cancelled(row)
        try:
            key = service.start('dub', value, trusted=True, output=SPEECH_OUTPUT, leaf=row['id'])['job']
            break
        except ValueError as error:
            if str(error) != 'busy':
                raise JobError(DUB_CODES.get(str(error), 'voice_failed'), 'The line could not be said (%s)' % error) from None
            # The engine takes one job at a time: wait for the page's own run to end rather than fail the request.
            began = began or time.monotonic()
            waits += 1
            if waits > 40:
                raise JobError('busy', 'The engine is busy with another job') from None
            _phase(row, 'waiting', waited_seconds=int(time.monotonic() - began))
            time.sleep(poll * 4)
    cancelled, state_row = False, {}
    while True:
        if row.get('_cancel') and not cancelled:
            service.cancel(key)
            cancelled = True
        try:
            state_row = service.status(key)
        except ValueError:
            raise JobError('voice_failed', 'The dubbing service lost the job') from None
        phase = state_row.get('phase')
        if phase in ('complete', 'failed', 'cancelled'):
            break
        if not cancelled:
            if phase in ('starting', 'preparing'):
                _phase(row, 'preparing')
            elif phase in ('loading', 'loaded'):
                _phase(row, 'loading')
            else:
                _phase(row, 'dubbing')
        time.sleep(poll)
    waited = time.monotonic()
    while service.busy() and time.monotonic() - waited < 60:
        time.sleep(.1)
    if state_row.get('phase') == 'failed':
        code = state_row.get('error')
        raise JobError(DUB_CODES.get(code, 'voice_failed'), 'The line could not be said (%s)' % code)
    if state_row.get('phase') == 'cancelled' or cancelled:
        raise JobError('cancelled', 'Cancelled')
    made = (state_row.get('lines') or [{}])[0]
    if made.get('code') or not made.get('file'):
        code = made.get('code') or 'voice_failed'
        raise JobError(DUB_CODES.get(code, 'voice_failed'), 'The line could not be said (%s)' % code)
    return dict(audio=dict(url=URL % made['file'], seconds=made.get('seconds'),
                           sample_rate=state_row.get('sample_rate'), backend=state_row.get('backend') or name or 'cosyvoice3',
                           voice=preset_name, routed_by=routed_by,
                           # A line made at the model's own pace is not "fitted"; the client decides nothing by this.
                           fitted=bool(made.get('fitted')), warning=made.get('warning')),
                seconds=made.get('seconds'), target_seconds=line['seconds'], text=text)
