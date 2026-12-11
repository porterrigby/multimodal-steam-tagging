#!/usr/bin/env python
"""Precompute frozen SigLIP 2 (NaFlex) image embeddings for every image in data/training_top100/games.parquet.

Companion to compute_clip_embeddings.py. It writes NEW files only.

Outputs (in --out-dir, default data/embeddings/):
    <name>.npy           float16 memmap, shape (n_images, 768). Row i = image i of the index.
    <name>_index.parquet columns: row, appID, kind ('header' | 'screenshot'), relpath.
                         Same rows and order as data/clip/clip_vitb16_index.parquet.
    <name>_meta.json     model and preprocessing settings
    <name>_progress.json rows completed so far (used to resume)

Model: google/siglip2-base-patch16-naflex (ViT-B/16, Apache 2.0, not gated). Feature: the vision tower's
`pooler_output` (attention-pooling head), which is SigLIP 2's image embedding (there is no extra projection).

Preprocessing: the model's own processor. NaFlex keeps each image's aspect ratio and resizes it to fit
--max-patches 16x16 patches (default 256, e.g. 12x20 patches for a 16:10 screenshot), so the whole frame is used.
Images of different shapes are padded and masked inside a batch; results match single-image inference.

Safety: refuses to write over existing outputs unless they belong to an unfinished run with identical settings
(which it resumes). Pick a new --name for a different configuration.

Usage:
    python compute_siglip_embeddings.py --limit 3000 --name siglip_test --out-dir /tmp/x   # quick test
    python compute_siglip_embeddings.py                                                    # full run (~20 min)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from compute_clip_embeddings import build_index   # identical image order to the CLIP features


class ImageDataset(Dataset):
    def __init__(self, img_dir, relpaths):
        self.img_dir, self.relpaths = img_dir, relpaths

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.img_dir, self.relpaths[i])) as im:
            return im.convert('RGB')


class Collate:
    """Runs the NaFlex processor inside the loader workers (one call per batch)."""

    def __init__(self, processor, max_patches):
        self.processor, self.max_patches = processor, max_patches

    def __call__(self, images):
        b = self.processor(images=images, max_num_patches=self.max_patches, return_tensors='pt')
        return b['pixel_values'], b['pixel_attention_mask'], b['spatial_shapes']


def _worker_init(_):
    torch.set_num_threads(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--games', default='data/training_top100/games.parquet')
    p.add_argument('--img-dir', default='data/images')
    p.add_argument('--out-dir', default='data/embeddings')
    p.add_argument('--name', default=None, help='default: siglip2_vitb16_naflex<max-patches>')
    p.add_argument('--model', default='google/siglip2-base-patch16-naflex')
    p.add_argument('--max-patches', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--prefetch', type=int, default=2)
    p.add_argument('--checkpoint-every', type=int, default=40, help='batches between progress checkpoints')
    p.add_argument('--limit', type=int, default=None, help='only embed the first N images (testing)')
    args = p.parse_args()
    name = args.name or f'siglip2_vitb16_naflex{args.max_patches}'

    os.makedirs(args.out_dir, exist_ok=True)
    emb_path = os.path.join(args.out_dir, f'{name}.npy')
    idx_path = os.path.join(args.out_dir, f'{name}_index.parquet')
    meta_path = os.path.join(args.out_dir, f'{name}_meta.json')
    prog_path = os.path.join(args.out_dir, f'{name}_progress.json')

    index = build_index(args.games)
    if args.limit:
        index = index.iloc[:args.limit]
    n = len(index)
    meta = {'model': args.model, 'mode': f'naflex, max {args.max_patches} patches, aspect ratio kept',
            'feature': 'vision pooler_output (attention-pool head)', 'n': n, 'games': args.games}

    # --- never overwrite: resume only an unfinished run with identical settings
    done = 0
    existing = [f for f in (emb_path, idx_path, meta_path, prog_path) if os.path.exists(f)]
    if existing:
        if not (os.path.exists(prog_path) and os.path.exists(meta_path) and os.path.exists(emb_path)):
            raise SystemExit(f'{existing} already exist (not a resumable run). Use a different --name.')
        if json.load(open(meta_path)) != json.loads(json.dumps(meta)):
            raise SystemExit(f'{meta_path} has different settings; use a different --name.')
        done = json.load(open(prog_path))['done']
        if done >= n:
            print(f'{emb_path} already complete ({n} rows); nothing to do')
            return
        print(f'resuming {name} at row {done}/{n}')
    else:
        json.dump(meta, open(meta_path, 'w'), indent=1)
        index.to_parquet(idx_path, index=False)

    device = 'cuda'
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16).vision_model.to(device).eval()
    processor = AutoImageProcessor.from_pretrained(args.model)
    dim = model.config.hidden_size
    emb = np.lib.format.open_memmap(emb_path, mode='r+' if done else 'w+', dtype=np.float16, shape=(n, dim))

    ds = ImageDataset(args.img_dir, index['relpath'].tolist()[done:])
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, shuffle=False, pin_memory=True,
                    prefetch_factor=args.prefetch, worker_init_fn=_worker_init,
                    collate_fn=Collate(processor, args.max_patches))

    def checkpoint(rows_done):
        emb.flush()
        with open(prog_path + '.tmp', 'w') as f:
            json.dump({'done': rows_done}, f)
        os.replace(prog_path + '.tmp', prog_path)

    start, pos = time.time(), done
    with torch.inference_mode(), tqdm(total=n, initial=done, unit='img', smoothing=0.05) as pbar:
        for b, (pv, mask, shapes) in enumerate(dl):
            out = model(pixel_values=pv.to(device, non_blocking=True).half(),
                        pixel_attention_mask=mask.to(device), spatial_shapes=shapes.to(device)).pooler_output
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
