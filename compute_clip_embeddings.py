#!/usr/bin/env python
"""Precompute frozen CLIP image embeddings for every image in data/training_top100/games.parquet.

Outputs (in --out-dir, default data/clip/):
    <name>.npy           float16 memmap, shape (n_images, hidden). Row i = image i of the index.
    <name>_index.parquet columns: row, appID, kind ('header' | 'screenshot'), relpath
    <name>_progress.json rows completed so far (used to resume)

We store the vision tower's pooled output (768-d for ViT-B/16), before CLIP's final linear projection.
The 512-d projected embedding is just `pooled @ visual_projection.T`, so nothing is lost and it can be
derived later (see `--help` for the model name; load CLIPVisionModelWithProjection to get the weights).

Preprocessing uses the model's own CLIPImageProcessor (resize short side 224, center crop 224, CLIP mean/std),
so embeddings match what `transformers` would produce for the same image.

Resumable: images are processed in a fixed order and progress is checkpointed; re-run to continue.

Usage:
    python compute_clip_embeddings.py --limit 2000 --name test   # quick test
    python compute_clip_embeddings.py                            # full run
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel


class ImageDataset(Dataset):
    def __init__(self, img_dir, relpaths, processor):
        self.img_dir, self.relpaths, self.processor = img_dir, relpaths, processor

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.img_dir, self.relpaths[i])) as im:
            return self.processor(images=im.convert('RGB'), return_tensors='pt')['pixel_values'][0]


def _worker_init(_):
    # The processor runs torch ops; without this every loader worker spawns one thread per core
    # and they thrash each other (observed: >10x slowdown).
    torch.set_num_threads(1)


def build_index(games_path):
    games = pd.read_parquet(games_path, columns=['appID', 'header_path', 'screenshot_paths'])
    rows = []
    for app, header, shots in zip(games['appID'], games['header_path'], games['screenshot_paths']):
        if isinstance(header, str):
            rows.append((app, 'header', header))
        rows.extend((app, 'screenshot', p) for p in shots)
    index = pd.DataFrame(rows, columns=['appID', 'kind', 'relpath'])
    index.insert(0, 'row', np.arange(len(index)))
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--games', default='data/training_top100/games.parquet')
    p.add_argument('--img-dir', default='data/images')
    p.add_argument('--out-dir', default='data/clip')
    p.add_argument('--name', default='clip_vitb16')
    p.add_argument('--model', default='openai/clip-vit-base-patch16')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--limit', type=int, default=None, help='only embed the first N images (testing)')
    p.add_argument('--prefetch', type=int, default=2, help='batches each worker prepares ahead')
    p.add_argument('--checkpoint-every', type=int, default=40, help='batches between progress checkpoints')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    emb_path = os.path.join(args.out_dir, f'{args.name}.npy')
    idx_path = os.path.join(args.out_dir, f'{args.name}_index.parquet')
    prog_path = os.path.join(args.out_dir, f'{args.name}_progress.json')

    index = build_index(args.games)
    if args.limit:
        index = index.iloc[:args.limit]
    n = len(index)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPVisionModel.from_pretrained(args.model).to(device).eval()
    if device == 'cuda':
        model = model.half()
    processor = CLIPImageProcessor.from_pretrained(args.model)
    dim = model.config.hidden_size

    # Resume if a matching run exists
    done = 0
    if os.path.exists(prog_path) and os.path.exists(emb_path):
        prog = json.load(open(prog_path))
        if prog.get('n') == n and prog.get('model') == args.model:
            done = prog['done']
        else:
            raise SystemExit(f'{prog_path} is from a different run (n/model mismatch); delete the outputs or use --name')
    mode = 'r+' if done else 'w+'
    emb = np.lib.format.open_memmap(emb_path, mode=mode, dtype=np.float16, shape=(n, dim))
    index.to_parquet(idx_path, index=False)
    if done >= n:
        print('already complete')
        return
    print(f'{n} images, {done} already done, device={device}, dim={dim}')

    ds = ImageDataset(args.img_dir, index['relpath'].tolist()[done:], processor)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=device == 'cuda',
                    shuffle=False, prefetch_factor=args.prefetch, worker_init_fn=_worker_init)
    # Queued batches are float32 (3x224x224x4 B = 0.6 MB/image) and live in shared memory:
    # workers * prefetch * batch_size * 0.6 MB must fit in RAM. Defaults: 12*2*256*0.6 MB ~= 3.7 GB.

    def checkpoint(rows_done):
        emb.flush()
        with open(prog_path + '.tmp', 'w') as f:
            json.dump({'n': n, 'done': rows_done, 'model': args.model, 'dim': dim}, f)
        os.replace(prog_path + '.tmp', prog_path)

    start, pos = time.time(), done
    with torch.inference_mode(), tqdm(total=n, initial=done, unit='img', smoothing=0.05) as pbar:
        for b, x in enumerate(dl):
            x = x.to(device, non_blocking=True)
            x = x.half() if device == 'cuda' else x
            out = model(pixel_values=x).pooler_output
            emb[pos:pos + len(out)] = out.float().cpu().numpy().astype(np.float16)
            pos += len(out)
            pbar.update(len(out))
            if (b + 1) % args.checkpoint_every == 0:
                checkpoint(pos)
    checkpoint(pos)
    elapsed = time.time() - start
    print(f'done: {pos - done} images in {elapsed / 60:.1f} min ({(pos - done) / elapsed:.0f} img/s) -> {emb_path}')


if __name__ == '__main__':
    main()
