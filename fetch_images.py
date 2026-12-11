#!/usr/bin/env python
"""Download Steam header images + screenshots listed in an image manifest, downscale, and store as WebP.

Input manifest (CSV, written by build_training_dataset.ipynb) columns:
    appID, kind ('header' | 'screenshot'), idx, url, relpath

Each image is downloaded into memory, downscaled so its short side is at most --short-side px
(aspect ratio kept, never upscaled), and written to <out-dir>/<relpath> as WebP.

Resumable: images whose output file already exists are skipped, and images previously logged as
permanently missing (HTTP 403/404/410) are skipped unless --retry-missing. Results are appended to
<out-dir>/fetch_log.csv. Safe to Ctrl-C and re-run.

Usage:
    python fetch_images.py --limit-apps 1000      # pilot on a random sample of games
    python fetch_images.py                        # full run
"""
import argparse
import asyncio
import csv
import io
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import aiohttp
import pandas as pd
from tqdm import tqdm

MISSING_STATUSES = {403, 404, 410}
RETRY_STATUSES = {429, 500, 502, 503, 504}
LOG_FIELDS = ['appID', 'relpath', 'status', 'http', 'bytes_in', 'bytes_out', 'error', 'ts']


# ---------------------------------------------------------------- image processing (runs in worker processes)
def process_image(data: bytes, out_path: str, short_side: int, quality: int) -> int:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        im = im.convert('RGB')
        w, h = im.size
        scale = short_side / min(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC, reducing_gap=2.0)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = out_path + '.tmp'
        im.save(tmp, 'WEBP', quality=quality, method=4)
    os.replace(tmp, out_path)  # atomic: a crash never leaves a half-written file that looks done
    return os.path.getsize(out_path)


# ---------------------------------------------------------------- downloader
class Fetcher:
    def __init__(self, args, log_writer, log_file, pbar):
        self.args = args
        self.log_writer, self.log_file, self.pbar = log_writer, log_file, pbar
        self.pause_until = 0.0              # global backoff after a 429
        self.pool = ProcessPoolExecutor(max_workers=args.workers)
        self.counts = {'ok': 0, 'missing': 0, 'error': 0}
        self.bytes_in = self.bytes_out = 0
        self.done = 0
        self.abort = None

    def log(self, row, status, http=None, bytes_in=0, bytes_out=0, error=''):
        self.log_writer.writerow({'appID': row.appID, 'relpath': row.relpath, 'status': status, 'http': http,
                                  'bytes_in': bytes_in, 'bytes_out': bytes_out, 'error': error[:200],
                                  'ts': int(time.time())})
        self.counts[status] += 1
        self.bytes_in += bytes_in
        self.bytes_out += bytes_out
        self.done += 1
        self.pbar.update(1)
        if self.done % 200 == 0:
            self.log_file.flush()
            self.pbar.set_postfix(ok=self.counts['ok'], miss=self.counts['missing'], err=self.counts['error'],
                                  down=f'{self.bytes_in / 1e9:.2f}GB', stored=f'{self.bytes_out / 1e9:.2f}GB')
        if self.done % 1000 == 0:
            free_gb = shutil.disk_usage(self.args.out_dir).free / 1e9
            if free_gb < self.args.min_free_gb:
                self.abort = f'free disk space {free_gb:.1f} GB < --min-free-gb {self.args.min_free_gb}'

    async def fetch_one(self, session, row):
        out_path = os.path.join(self.args.out_dir, row.relpath)
        last_err = ''
        for attempt in range(self.args.max_retries + 1):
            wait = self.pause_until - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                async with session.get(row.url) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        loop = asyncio.get_running_loop()
                        try:
                            size = await loop.run_in_executor(self.pool, process_image, data, out_path,
                                                              self.args.short_side, self.args.quality)
                        except Exception as e:  # corrupt / non-image payload
                            return self.log(row, 'error', 200, len(data), 0, f'decode: {e!r}')
                        return self.log(row, 'ok', 200, len(data), size)
                    if resp.status in MISSING_STATUSES:
                        return self.log(row, 'missing', resp.status)
                    last_err = f'http {resp.status}'
                    if resp.status not in RETRY_STATUSES:
                        return self.log(row, 'error', resp.status, error=last_err)
                    if resp.status == 429:
                        retry_after = float(resp.headers.get('Retry-After', 0) or 0)
                        self.pause_until = max(self.pause_until, time.monotonic() + max(retry_after, 2 ** attempt * 5))
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_err = repr(e)
            await asyncio.sleep(min(60, 2 ** attempt) + random.random())
        return self.log(row, 'error', error=f'retries exhausted: {last_err}')

    async def run(self, rows):
        queue = asyncio.Queue(maxsize=self.args.concurrency * 4)
        timeout = aiohttp.ClientTimeout(total=60, sock_connect=15, sock_read=30)
        connector = aiohttp.TCPConnector(limit=self.args.concurrency, ttl_dns_cache=3600)
        headers = {'User-Agent': 'Mozilla/5.0 (research dataset builder)'}

        async with aiohttp.ClientSession(timeout=timeout, connector=connector, headers=headers) as session:
            async def worker():
                while True:
                    row = await queue.get()
                    try:
                        if row is not None and self.abort is None:
                            await self.fetch_one(session, row)
                    finally:
                        queue.task_done()
                    if row is None:
                        return

            workers = [asyncio.create_task(worker()) for _ in range(self.args.concurrency)]
            for row in rows:
                if self.abort:
                    break
                await queue.put(row)
            for _ in workers:
                await queue.put(None)
            await asyncio.gather(*workers)
        self.pool.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', default='data/training_top100/image_manifest.csv')
    p.add_argument('--out-dir', default='data/images')
    p.add_argument('--concurrency', type=int, default=32, help='simultaneous HTTP requests')
    p.add_argument('--workers', type=int, default=8, help='processes for decode/resize/encode')
    p.add_argument('--short-side', type=int, default=224)
    p.add_argument('--quality', type=int, default=80)
    p.add_argument('--max-retries', type=int, default=5)
    p.add_argument('--min-free-gb', type=float, default=5.0)
    p.add_argument('--limit-apps', type=int, default=None, help='only fetch a random sample of N games (pilot)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--retry-missing', action='store_true', help='re-request images previously logged as 403/404/410')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = pd.read_csv(args.manifest, dtype={'appID': str})

    if args.limit_apps:
        apps = manifest['appID'].drop_duplicates().sample(n=args.limit_apps, random_state=args.seed)
        manifest = manifest[manifest['appID'].isin(set(apps))]

    log_path = os.path.join(args.out_dir, 'fetch_log.csv')
    skip = set()
    if os.path.exists(log_path) and not args.retry_missing:
        prev = pd.read_csv(log_path, usecols=['relpath', 'status'])
        skip = set(prev.loc[prev['status'] == 'missing', 'relpath'])

    print(f'scanning {len(manifest)} manifest entries for existing files...', file=sys.stderr)
    todo = [r for r in manifest.itertuples(index=False)
            if r.relpath not in skip and not os.path.exists(os.path.join(args.out_dir, r.relpath))]
    print(f'{len(manifest) - len(todo)} already done/missing, {len(todo)} to fetch', file=sys.stderr)
    if not todo:
        return

    new_log = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f, tqdm(total=len(todo), unit='img', smoothing=0.05) as pbar:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_log:
            writer.writeheader()
        fetcher = Fetcher(args, writer, f, pbar)
        start = time.time()
        try:
            asyncio.run(fetcher.run(todo))
        except KeyboardInterrupt:
            print('\ninterrupted; progress is saved, re-run to resume', file=sys.stderr)
        finally:
            f.flush()
        elapsed = time.time() - start

    c = fetcher.counts
    print(f'\ndone in {elapsed / 60:.1f} min: ok={c["ok"]} missing={c["missing"]} error={c["error"]}  '
          f'downloaded={fetcher.bytes_in / 1e9:.2f} GB stored={fetcher.bytes_out / 1e9:.2f} GB  '
          f'({fetcher.done / max(elapsed, 1e-9):.1f} img/s)', file=sys.stderr)
    if fetcher.abort:
        print(f'ABORTED: {fetcher.abort}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
