"""The interval filter and the frame sampling of a video again, with other values and without a new fit (takes seconds).

    python tools/filter_interval.py --json <output>/per_frame_annot/<name>.json --out <json> [--min_keep_sec 0] [--sample_fps 5] ...

Values that are not given come from the config stored in the json. --multi_ratio 0 and --min_keep_sec 0 turn a rule off."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dhrp_annot.output import final_json, load_json, save_json

RULES = ('multi_ratio', 'window_sec', 'multi_frac', 'pad_sec', 'min_keep_sec')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', type=Path, required=True)
    ap.add_argument('--out', type=Path, help='default: <output>/final_annot/<name>.json')
    for k in (*RULES, 'sample_fps'):
        ap.add_argument('--' + k, type=float)
    opts = ap.parse_args()
    data = load_json(opts.json)
    if 'timeline' not in data or 'num_final' in data['filter']:
        ap.error(f'{opts.json} is not a per_frame_annot json of a video')

    cfg = data['config']
    given = lambda k, default: default if getattr(opts, k) is None else getattr(opts, k)
    final = final_json(data, {k: given(k, cfg['interval_filter'][k]) for k in RULES}, given('sample_fps', cfg['sample_fps']))
    out = opts.out or opts.json.resolve().parent.parent / 'final_annot' / opts.json.name
    save_json(out, final)
    f = final['filter']
    print(f'{opts.json.stem}: {f["num_input"]} frames, {f["num_valid"]} valid ({100 * f["valid_ratio"]:.1f}%), {f["num_final"]} written to {out}')
    print({r: n for r, n in f['reasons'].items() if n})
