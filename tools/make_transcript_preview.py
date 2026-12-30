"""Generate optional, on-demand stills for transcript seeks (requires ffmpeg and cwebp)."""
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / 'site/assets/video'
WIDTH, HEIGHT = 512, 288


def main():
    rows = json.loads((ROOT / 'site_src/data/film_captions.json').read_text())
    # Same first visible 30 fps frame as wireFilm in site.js.
    frames = [math.ceil(r['start'] * 30 - 1e-6) for r in rows]
    if not frames or frames != sorted(set(frames)):
        raise ValueError('Expected distinct cue frames in chronological order')
    select = '+'.join(f'eq(n\\,{i})' for i in frames)
    filters = f'select={select},scale={WIDTH}:{HEIGHT}:flags=lanczos'
    pixels = subprocess.check_output([
        'ffmpeg', '-nostdin', '-v', 'error', '-i', VIDEO/'manyworlds_promo.mp4',
        '-an', '-vf', filters, '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-',
    ])
    stride = WIDTH * HEIGHT * 3
    if len(pixels) != len(frames) * stride:
        raise ValueError('Film and transcript do not have matching timestamps')
    out = VIDEO / 'transcript'
    out.mkdir(exist_ok=True)
    header = f'P6\n{WIDTH} {HEIGHT}\n255\n'.encode()
    for i in range(len(frames)):
        frame = header + pixels[i * stride:(i + 1) * stride]
        subprocess.run(['cwebp', '-quiet', '-q', '78', '-o', out / f'{i:02d}.webp', '--', '-'],
                       input=frame, check=True)
    print(len(frames), 'transcript previews written to', out)


if __name__ == '__main__':
    main()
