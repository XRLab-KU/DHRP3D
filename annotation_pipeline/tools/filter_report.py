"""Table of the automatic filtering over many annotation files.

    python tools/filter_report.py <output>/final_annot [more json files or folders] [--csv report.csv]

Columns: input frames, frames excluded by each reason (a frame counts once, at the first check it fails), valid frames, valid %."""
import argparse
import csv
import json
from pathlib import Path

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', type=Path, nargs='+')
    ap.add_argument('--csv', type=Path)
    opts = ap.parse_args()
    files = [f for p in opts.paths for f in (sorted(p.glob('*.json')) if p.is_dir() else [p])]
    if not files:
        ap.error('no json files')

    stats = [(f.stem, json.loads(f.read_text(encoding='utf-8'))['filter']) for f in files]
    reasons = list(dict.fromkeys(r for _, s in stats for r in s['reasons']))
    rows = [[name, s['num_input'], *(s['reasons'].get(r, 0) for r in reasons), s['num_valid']] for name, s in stats]
    rows.append(['total', *map(sum, list(zip(*rows))[1:])])
    table = [['name', 'input', *reasons, 'valid', 'valid %'], *([*r, f'{100 * r[-1] / max(r[1], 1):.1f}'] for r in rows)]
    width = [max(len(str(x)) for x in col) for col in zip(*table)]
    for r in table:
        print('  '.join(str(x).rjust(w) if i else str(x).ljust(w) for i, (x, w) in enumerate(zip(r, width))))
    if opts.csv:
        with open(opts.csv, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(table)
