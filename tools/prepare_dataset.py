import argparse
import csv
import glob
import os
import time
from collections import defaultdict
from multiprocessing import Pool

import cv2
from tqdm import tqdm

WAIT = 5  # seconds between downloads, to not look like a bot
FORM = 'https://docs.google.com/forms/d/e/1FAIpQLSdnBUH0awYqyU-oUI6gsg_-WNlWULdZb-eksVcQfuxrVs0XiQ/viewform?usp=dialog'
COOKIES_HELP = 'https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp'
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95]


class Quiet:
    """yt-dlp logger that prints nothing (errors are reported through DownloadError)."""
    def debug(self, msg): pass
    def info(self, msg): pass
    def warning(self, msg): pass
    def error(self, msg): pass


class ByteBar:
    """yt-dlp progress hook: a tqdm bar (bytes) for the file being downloaded, under the videos bar."""
    def __init__(self):
        self.bar = None

    def hook(self, d):
        if d['status'] == 'downloading':
            total = d.get('total_bytes') or d.get('total_bytes_estimate')
            if self.bar is None:
                self.bar = tqdm(total=total, unit='B', unit_scale=True, unit_divisor=1024, leave=False,
                                desc=d['info_dict'].get('id', ''), position=1)
            if total and self.bar.total != total:
                self.bar.total = total
            self.bar.n = d.get('downloaded_bytes', 0)
            self.bar.refresh()
        elif d['status'] in ('finished', 'error'):
            self.close()

    def close(self):
        if self.bar is not None:
            self.bar.close()
            self.bar = None


def source(src, i):
    """The downloaded file of this id, or None (an interrupted download leaves <id>.<ext>.part)."""
    files = [p for p in glob.glob(os.path.join(src, i + '.*')) if not p.endswith('.part')]
    return files[0] if files else None


def reason(msg):
    m = msg.lower()
    if 'not a bot' in m or 'sign in to confirm' in m:
        return 'bot check'
    if 'unavailable' in m or 'private' in m or 'removed' in m or 'terminated' in m:
        return 'unavailable'
    return 'error'


def write_failed(path, args, failed, used_by, split):
    n_test = sum(split[i] == 'test' for i in failed)
    lines = [f'{len(failed)} of {len(used_by)} source videos could not be downloaded '
             f'({n_test} of them are needed for the test set).', '',
             f'# {"youtube_id":12s} {"split":6s} {"reason":12s} {"url":44s} used by']
    for i in sorted(failed, key=lambda i: split[i] != 'test'):  # test first
        lines.append(f'  {i:12s} {split[i]:6s} {failed[i]:12s} {"https://www.youtube.com/watch?v=" + i:44s} '
                     f'{" ".join(used_by[i])}')
    lines += ['', 'How to get them:',
              '- bot check ("Sign in to confirm you\'re not a bot"): re-run with cookies of a signed-in YouTube session,',
              f'    python tools/prepare_dataset.py -src {args.src} -out {args.out} -cookies cookies.txt',
              f'  (export cookies.txt: {COOKIES_HELP})',
              f'- or download the video yourself and save it as {args.src}/<youtube_id>.mp4, then re-run.',
              f'- unavailable (removed / private): request it via {FORM}',
              'Re-running retries only the videos above and extracts their frames.']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def download(args, used_by, split):
    """Download the missing sources; -> {youtube_id: reason} of the ones that failed."""
    import yt_dlp  # only needed here (-skip_download works without it)
    os.makedirs(args.src, exist_ok=True)
    # test sources first (they are required), CSV order within each split; a failure never stops the run
    todo = [i for i in sorted(used_by, key=lambda i: split[i] != 'test') if not source(args.src, i)]
    print(f'{len(used_by)} source videos: {len(used_by) - len(todo)} already in {args.src}, {len(todo)} to download')
    bytebar = ByteBar()
    opts = {'format': 'bv*[ext=mp4]/bv*', 'outtmpl': os.path.join(args.src, '%(id)s.%(ext)s'), 'nooverwrites': True,
            'quiet': True, 'no_warnings': True, 'noprogress': True, 'logger': Quiet(),
            'progress_hooks': [bytebar.hook]}
    if args.cookies:
        opts['cookiefile'] = args.cookies
    failed = {}
    with yt_dlp.YoutubeDL(opts) as ydl:
        for attempt in range(args.retries + 1):
            if attempt:  # retry the failed ones after the others; removed / private videos are not retried
                todo = [i for i in todo if failed.get(i) not in (None, 'unavailable')]
                time.sleep(WAIT if todo else 0)
            if not todo:
                break
            desc = 'download' if not attempt else f'retry {attempt}/{args.retries}'
            bar = tqdm(todo, desc=desc, unit='video', position=0, dynamic_ncols=True)
            for n, i in enumerate(bar, 1):
                bar.set_postfix_str(f'{i} ({split[i]})')
                if n > 1:
                    time.sleep(WAIT)
                try:
                    ydl.download([f'https://www.youtube.com/watch?v={i}'])
                    ok = bool(source(args.src, i))
                    msg = '' if ok else 'no file written'
                except Exception as e:  # DownloadError or anything else: record it and go on
                    ok, msg = False, str(e)
                bytebar.close()
                if ok:
                    failed.pop(i, None)
                else:
                    failed[i] = reason(msg)
                bar.write(f'{i} ({split[i]}): {"ok" if ok else "FAILED (" + failed[i] + ")"}')
            bar.close()

    path = os.path.join(os.path.dirname(os.path.normpath(args.src)), 'failed.txt')
    if failed:
        if args.video is None:
            write_failed(path, args, failed, used_by, split)
        print(f'{len(failed)} source videos failed' + (f' -> see {path}' if args.video is None else ''))
    elif args.video is None and os.path.exists(path):
        os.remove(path)
    return failed


def extract_one(job):
    """Decode one source video and save its frames. -> (youtube_id, saved, frames past the end of the video)."""
    i, path, out, rows = job
    want = defaultdict(list)
    for r in rows:
        want[int(r['src_frame'])].append(r)
    cap = cv2.VideoCapture(path)
    n, last, saved = -1, max(want), 0
    while n < last:
        if not cap.grab():
            break
        n += 1
        if n not in want:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        for r in want.pop(n):
            w, h = int(r['width']), int(r['height'])
            if (frame.shape[1], frame.shape[0]) != (w, h):
                interp = cv2.INTER_AREA if frame.shape[1] > w else cv2.INTER_LINEAR
                img = cv2.resize(frame, (w, h), interpolation=interp)
            else:
                img = frame
            dst = os.path.join(out, r['img'])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not cv2.imwrite(dst, img, JPEG):
                raise IOError(f'cannot write {dst}')
            saved += 1
    cap.release()
    return i, saved, sorted(r['img'] for rs in want.values() for r in rs)


def extract(args, rows):
    """Extract the frames not yet in <out> from the sources in <src>; -> sources whose video ended too early."""
    todo = defaultdict(list)  # youtube_id -> rows still to extract
    for r in rows:
        if not os.path.isfile(os.path.join(args.out, r['img'])):
            todo[r['youtube_id']].append(r)
    jobs = [(i, source(args.src, i), args.out, rs) for i, rs in todo.items() if source(args.src, i)]
    n = sum(len(j[3]) for j in jobs)
    print(f'{len(rows)} frames: {len(rows) - sum(len(v) for v in todo.values())} already in {args.out}, '
          f'{n} to extract from {len(jobs)} source videos')
    short = []
    if not jobs:
        return short
    jobs.sort(key=lambda j: -len(j[3]))  # the largest first, so the pool ends together
    with Pool(min(args.workers, len(jobs))) as pool:
        bar = tqdm(total=n, desc='extract', unit='frame', dynamic_ncols=True)
        for i, saved, past in pool.imap_unordered(extract_one, jobs):
            bar.update(saved + len(past))
            bar.set_postfix_str(i)
            if past:
                short.append((i, past))
        bar.close()
    return short


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-csv', default='data/DHRP3D_dataset/frames.csv', help='frames.csv from DHRP3D_dataset.zip')
    ap.add_argument('-src', default='data/sources', help='source videos (failed.txt goes next to it)')
    ap.add_argument('-out', default='data/DHRP3D_dataset', help='data_root: images go to <out>/<img>')
    ap.add_argument('-video', default=None, help='only the frames of this video (folder name in img)')
    ap.add_argument('-cookies', default=None, help='cookies.txt of a signed-in YouTube session')
    ap.add_argument('-retries', type=int, default=3, help='rounds of retrying the failed downloads')
    ap.add_argument('-workers', type=int, default=4, help='source videos decoded in parallel')
    ap.add_argument('-skip_download', action='store_true', help='only extract, from the sources already in -src')
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        raise SystemExit(f'{args.csv} not found: it comes in DHRP3D_dataset.zip. Complete the Google Form ({FORM}) '
                         f'for the download link and unzip DHRP3D_dataset.zip into {args.out}.')
    rows, used_by, split = [], {}, {}
    with open(args.csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):  # unique ids in CSV order -> the videos that use them; 'test' if any is a test video
            parts = r['img'].split('/')  # test/<video>/<N>.jpg or train/robot/<video>/<N>.jpg
            video, i = parts[-2], r['youtube_id']
            if args.video not in (None, video):
                continue
            rows.append(r)
            if video not in used_by.setdefault(i, []):
                used_by[i].append(video)
            if split.get(i) != 'test':
                split[i] = parts[0]
    if not rows:
        raise SystemExit(f'no frames of -video {args.video} in {args.csv} (not on YouTube, or a wrong name)')

    failed = {} if args.skip_download else download(args, used_by, split)
    short = extract(args, rows)

    missing = [r for r in rows if not os.path.isfile(os.path.join(args.out, r['img']))]
    print(f'{len(rows) - len(missing)} of {len(rows)} frames in {args.out}')
    if not missing:
        return
    by = defaultdict(int)
    for r in missing:
        by[r['youtube_id']] += 1
    for i, past in short:
        print(f'  {i}: the video ends before {len(past)} of its frames (e.g. {past[0]}): not the expected file?')
    absent = sorted(i for i in by if not source(args.src, i))
    if absent:
        print(f'  {len(absent)} source videos not in {args.src} ({sum(by[i] for i in absent)} frames): '
              + ' '.join(f'{i}{" (" + failed[i] + ")" if i in failed else ""}' for i in absent))
        print('  ' + ('see failed.txt next to it; re-run to retry' if failed and args.video is None
                      else 're-run without -skip_download to download them' if args.skip_download
                      else 're-run to retry'))
    raise SystemExit(1)


if __name__ == '__main__':
    main()
