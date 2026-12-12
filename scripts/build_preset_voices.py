"""Write the preset voices that ship with the dubbing pack.

A preset voice is one short recording plus what it says: both engines take it as a reference, so a preset is made by
speaking a fixed sentence in a known voice once and keeping the result. The dubbing model has no built-in speaker list
(`CosyVoice3` is used zero-shot or by instruction), so every preset is generated here from a source recording that the
project is allowed to ship.

Run on a machine with the dubbing pack and a GPU:

    python scripts/build_preset_voices.py --sources preset_sources.json

`sources` is a JSON list of {id, language, gender, name, prompt_wav, prompt_text, text}: the recording to copy, what it
says, and the sentence to say in it. The output is `<model root>/dubbing/cosyvoice3/voices/`, with `manifest.json` that
`freevideo_engine/agent/speech.py` reads back. Nothing is downloaded here.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freevideo_engine.dubbing import backends, pack, wavio  # noqa: E402
from freevideo_engine.paths import model_root  # noqa: E402

SCHEMA = 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_sources(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = value.get('voices') if isinstance(value, dict) else value
    if not isinstance(rows, list) or not rows:
        raise SystemExit('A list of voices is required')
    seen = set()
    clean = []
    for row in rows:
        if not isinstance(row, dict):
            raise SystemExit('Every voice must be an object')
        for key in ('id', 'prompt_wav', 'prompt_text', 'text'):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise SystemExit('Voice %r needs a non-empty %s' % (row.get('id'), key))
        if row['id'] in seen:
            raise SystemExit('Voice %r appears twice' % row['id'])
        seen.add(row['id'])
        clean.append(row)
    return clean


def build(rows, *, model_dir, out, device, overwrite=False):
    backend = backends.create('cosyvoice3', str(model_dir), device=device)
    out.mkdir(parents=True, exist_ok=True)
    voices = []
    try:
        for row in rows:
            target = out / ('%s.wav' % row['id'])
            if target.exists() and not overwrite:
                print('keep  %s' % target.name)
            else:
                samples, rate = backend.synth(row['text'].strip(), str(Path(row['prompt_wav']).resolve()),
                                              row['prompt_text'].strip(), 1.0, None)
                wavio.write(str(target), samples, rate)
                print('write %s (%.2f s)' % (target.name, len(samples) / rate))
            voices.append(dict(id=row['id'], file=target.name, text=row['text'].strip(),
                               language=row.get('language') or '', gender=row.get('gender') or '',
                               name=row.get('name') or {},
                               license=row.get('license') or 'Apache-2.0',
                               source=row.get('source') or Path(row['prompt_wav']).name,
                               prompt_sha256=digest(row['prompt_wav']),
                               generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
    finally:
        backend.close()
    manifest = dict(schema=SCHEMA, engine='cosyvoice3', generated=datetime.datetime.now(
        datetime.timezone.utc).isoformat(timespec='seconds'), voices=voices)
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('manifest: %d voices -> %s' % (len(voices), out / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sources', type=Path, required=True, help='JSON list of the voices to make')
    parser.add_argument('--model-dir', type=Path, default=None, help='The dubbing model folder (default: the pack)')
    parser.add_argument('--out', type=Path, default=None, help='Where the wavs and manifest go (default: the pack)')
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--overwrite', action='store_true', help='Make every voice again')
    args = parser.parse_args()
    folder = pack.directory(model_root()) if args.model_dir is None else args.model_dir
    out = (folder / 'voices') if args.out is None else args.out
    if not folder.is_dir():
        raise SystemExit('The dubbing model is not installed: %s' % folder)
    build(read_sources(args.sources), model_dir=folder, out=out, device=args.device, overwrite=args.overwrite)


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUTF8', '1')
    main()
