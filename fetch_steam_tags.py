#!/usr/bin/env python
"""Fetch each game's Steam store tag ids and write the tag lookup (data/steam_tag_lookup.csv.gz).

The committed data/steam_tag_lookup.csv.gz is the source of truth for the project's datasets. This script is the
record of how it was made, and regenerates it only if it is missing. If the output file already exists, nothing is
fetched. Tags on Steam change over time, so a fresh fetch will not exactly match the committed snapshot (fetched
around October 2026). To compare, fetch into a different path with --out.

Source: https://api.steamcmd.net/v1/info/<appID>, field data[<appID>].common.store_tags. This is a Python port of
the original lookup script (JavaScript, by a teammate), changed to match the committed file:
- store_tags is an object {"0": id, "1": id, ...}. Its values are taken in numeric key order (what JavaScript's
  Object.values does) and written as "[id,id,...]" with no spaces. Empty store_tags gives "[]".
- Games with no store_tags (no `common` section, or no `store_tags` in it) are written as "[ERROR]".
- Transient failures (network errors, HTTP 429/5xx, invalid JSON) are retried with backoff. A game that still fails
  after --max-retries is also written as "[ERROR]".
- Input is the appID column of data/filtered_en_games.parquet, and output rows are in that order.

Output: gzipped CSV with columns appID, tag_ids.

Resumable: results are appended to <out>.partial.csv as they arrive. A re-run skips games already in it, and the
final file is written (and the partial file deleted) only once every game is done. Safe to Ctrl-C and re-run.

Usage:
    python fetch_steam_tags.py                                       # no-op if data/steam_tag_lookup.csv.gz exists
    python fetch_steam_tags.py --out /tmp/tags_now.csv.gz --limit 200   # small sample fetch for comparison
"""
import argparse
import asyncio
import csv
import json
import os
import sys

import aiohttp
import pandas as pd
from tqdm import tqdm

API_URL = 'https://api.steamcmd.net/v1/info/{}'
RETRY_STATUSES = {429, 500, 502, 503, 504}


def parse_tags(app_id: int, payload: dict) -> str:
    """Tag ids as the original script formatted them, or [ERROR] if the game has no store_tags."""
    try:
        store_tags = payload['data'][str(app_id)]['common']['store_tags']
    except (KeyError, TypeError):
        return '[ERROR]'
    if not isinstance(store_tags, dict):
        return '[ERROR]'
    return '[' + ','.join(str(store_tags[k]) for k in sorted(store_tags, key=int)) + ']'


async def fetch_one(session, app_id, max_retries):
    for attempt in range(max_retries + 1):
        try:
            async with session.get(API_URL.format(app_id)) as resp:
                if resp.status in RETRY_STATUSES:
                    raise aiohttp.ClientResponseError(resp.request_info, resp.history, status=resp.status)
                payload = json.loads(await resp.text())
            return parse_tags(app_id, payload)
        except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
            if attempt == max_retries:
                tqdm.write(f'{app_id}: giving up after {max_retries} retries ({e!r})')
                return '[ERROR]'
            await asyncio.sleep(min(60, 2 ** attempt))


async def fetch_all(app_ids, partial_path, concurrency, max_retries):
    queue = asyncio.Queue()
    for a in app_ids:
        queue.put_nowait(a)
    new_file = not os.path.exists(partial_path)
    with open(partial_path, 'a', newline='') as f, tqdm(total=len(app_ids), unit='game') as pbar:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['appID', 'tag_ids'])
        timeout = aiohttp.ClientTimeout(total=60)
        headers = {'User-Agent': 'Mozilla/5.0 (research dataset builder)'}
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
            async def worker():
                while not queue.empty():
                    app_id = queue.get_nowait()
                    writer.writerow([app_id, await fetch_one(session, app_id, max_retries)])
                    pbar.update(1)
                    if pbar.n % 500 == 0:
                        f.flush()
            await asyncio.gather(*(worker() for _ in range(concurrency)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--games', default='data/filtered_en_games.parquet', help='parquet with an appID column')
    p.add_argument('--out', default='data/steam_tag_lookup.csv.gz')
    p.add_argument('--concurrency', type=int, default=20, help='simultaneous HTTP requests (original: 20)')
    p.add_argument('--max-retries', type=int, default=5)
    p.add_argument('--limit', type=int, default=None, help='only fetch the first N games (for testing)')
    args = p.parse_args()

    if os.path.exists(args.out):
        print(f'{args.out} already exists; nothing to fetch. Use --out <other path> to fetch a fresh copy.')
        return

    app_ids = pd.read_parquet(args.games, columns=['appID'])['appID'].astype(int).tolist()
    if args.limit:
        app_ids = app_ids[:args.limit]

    partial = args.out + '.partial.csv'
    done = set()
    if os.path.exists(partial):
        done = set(pd.read_csv(partial, dtype={'appID': int, 'tag_ids': str})['appID'])
        print(f'resuming: {len(done)} games already fetched')
    todo = [a for a in app_ids if a not in done]
    if todo:
        asyncio.run(fetch_all(todo, partial, args.concurrency, args.max_retries))

    got = pd.read_csv(partial, dtype={'appID': int, 'tag_ids': str}).drop_duplicates('appID', keep='last')
    got = got.set_index('appID').reindex(app_ids)
    if got['tag_ids'].isna().any():
        sys.exit(f'{got["tag_ids"].isna().sum()} games still missing; re-run to resume')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    got.reset_index().to_csv(args.out, index=False, compression={'method': 'gzip', 'mtime': 0})
    os.remove(partial)
    n_err = (got['tag_ids'] == '[ERROR]').sum()
    print(f'wrote {len(got)} games to {args.out} ({n_err} [ERROR])')


if __name__ == '__main__':
    main()
