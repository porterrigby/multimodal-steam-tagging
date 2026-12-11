#!/usr/bin/env python
"""Generate train_text_only.ipynb and train_image_only.ipynb from train_fusion.ipynb.

The single-modality baselines must match the fused model as closely as possible, so they are derived from
train_fusion.ipynb by a small set of exact, asserted source edits; everything else (data, splits, tokenization,
image features, batch order, optimizer, schedule, eval, thresholds, logging, ntfy, stop/resume, outputs) is
byte-identical. Re-run this after changing train_fusion.ipynb so the baselines stay in sync.

What differs from the fused model:
  * model: one modality's input path, then the SAME MLP head as the fused head
    (Linear(in, head_hidden) -> GELU -> Dropout -> Linear(head_hidden, n_labels)); no auxiliary heads
  * loss: plain BCE on that one head (the fused run uses BCE(fused) + aux_weight * (BCE(text) + BCE(image)))
  * checkpoint selection / early stopping use that head's val mAP
  * defaults match the main fused run (data/training_top100, 5 epochs, CLIP ViT-B/16, mean+max pooling)
  * run names get a suffix (-textonly / -imageonly); models are saved to models/<kind>-<run>

Never overwrites: refuses if an output notebook already exists (pass --force to regenerate).
Usage:  python make_unimodal_notebooks.py [--force]
"""
import ast
import os
import sys

import nbformat

SRC = 'train_fusion.ipynb'


def sub(src, old, new, count=1):
    n = src.count(old)
    assert n == count, f'expected {count} occurrence(s) of {old[:70]!r}, found {n}'
    return src.replace(old, new)


PLOT = '''matplotlib.use('Agg')   # render to files during training; plots are shown explicitly at the end
METRICS_PATH = f'{RUN_DIR}/metrics.jsonl'
tb = SummaryWriter(f'{RUN_DIR}/tb')

def log_event(**kw):
    kw['time'] = time.time()
    with open(METRICS_PATH, 'a') as f:
        f.write(json.dumps(kw) + '\\n')

def write_status(text):
    with open(f'{RUN_DIR}/status.txt.tmp', 'w') as f:
        f.write(text + '\\n')
    os.replace(f'{RUN_DIR}/status.txt.tmp', f'{RUN_DIR}/status.txt')

def plot_curves(metrics_path=METRICS_PATH, save_path=f'{RUN_DIR}/loss_curves.png'):
    rows = [json.loads(l) for l in open(metrics_path)]
    tr = pd.DataFrame([r for r in rows if r['type'] == 'train'])
    va = pd.DataFrame([r for r in rows if r['type'] == 'val'])
    ep = [r['step'] for r in rows if r['type'] == 'epoch_end']
    h = MAIN
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    if len(tr):
        a1.plot(tr['step'], tr[f'loss_{h}'], color='#4C78A8', alpha=0.25, lw=1)
        a1.plot(tr['step'], tr[f'loss_{h}'].rolling(10, min_periods=1).mean(), color='#4C78A8', lw=2, label=f'train {h} (smoothed)')
    if len(va):
        a1.plot(va['step'], va[f'loss_{h}'], color='#F58518', marker='o', ms=3, lw=2, label=f'val {h}')
        a2.plot(va['step'], va[f'mAP_{h}'], color='#54A24B', marker='o', ms=3, lw=2, label=f'mAP {h}')
        a2.plot(va['step'], va[f'f1_macro_{h}'], color='#B279A2', marker='o', ms=3, lw=1.5, label=f'macro F1 {h} @0.5')
        a2.plot(va['step'], va[f'f1_micro_{h}'], color='#9D755D', marker='o', ms=3, lw=1.5, label=f'micro F1 {h} @0.5')
        best = va.loc[va[f'mAP_{h}'].idxmax()]
        for a in (a1, a2):
            a.axvline(best['step'], color='gray', lw=1, ls='-.', alpha=0.8)
        a2.annotate(f"best {best[f'mAP_{h}']:.4f}", (best['step'], best[f'mAP_{h}']), textcoords='offset points',
                    xytext=(5, 6), fontsize=8, color='gray')
    for a in (a1, a2):
        for s in ep:
            a.axvline(s, color='lightgray', lw=0.8, zorder=0)
        a.set_xlabel('step (light lines = epoch ends)')
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    a1.set_title('BCE loss')
    a2.set_title('Validation metrics')
    fig.suptitle(RUN_NAME, fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    return fig'''

MODEL = {
    'text': '''HEADS = ['text']   # one head, named after its modality so results.csv / predictions.npz line up with the fused run
MAIN = HEADS[0]

class TextTagger(nn.Module):
    """BERT-only baseline. Same text path as FusionTagger (BERT [CLS] -> LayerNorm) and the same MLP head
    (depth and width) as its fused head; no image inputs, no auxiliary heads."""
    def __init__(self, bert_name, n_labels, hidden, dropout):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        d = self.bert.config.hidden_size
        self.ln_text = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels))

    def forward(self, input_ids, attention_mask, clip):   # clip is ignored (kept so batching/eval code is unchanged)
        cls = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return {'text': self.head(self.ln_text(cls))}

model = TextTagger(CFG['model_name'], L, CFG['head_hidden'], CFG['dropout']).to(device)
n_bert = sum(p.numel() for p in model.bert.parameters())
n_head = sum(p.numel() for n, p in model.named_parameters() if not n.startswith('bert.'))
print(f'BERT params {n_bert / 1e6:.1f}M, head params {n_head / 1e6:.2f}M')''',
    'image': '''HEADS = ['image']   # one head, named after its modality so results.csv / predictions.npz line up with the fused run
MAIN = HEADS[0]

class ImageTagger(nn.Module):
    """Image-only baseline over the same frozen, precomputed image features as FusionTagger. Same image path
    (per-part LayerNorm on header and pooled screenshots, plus presence flags) and the same MLP head (depth and
    width) as its fused head; no text input (no BERT), no auxiliary heads."""
    def __init__(self, n_labels, clip_dim, hidden, dropout, shot_parts=2):
        super().__init__()
        self.clip_dim = clip_dim
        self.ln_header = nn.LayerNorm(clip_dim)
        self.shots_dim = shot_parts * clip_dim          # 2*D for mean ‖ max, D for mean-only or max-only
        self.ln_shots = nn.LayerNorm(self.shots_dim)
        img_dim = clip_dim + self.shots_dim + 2
        self.head = nn.Sequential(nn.Linear(img_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels))

    def forward(self, input_ids, attention_mask, clip):   # text inputs are ignored (kept so batching/eval code is unchanged)
        D, S = self.clip_dim, self.shots_dim
        img = torch.cat([self.ln_header(clip[:, :D]), self.ln_shots(clip[:, D:D + S]), clip[:, D + S:]], dim=1)
        return {'image': self.head(img)}

model = ImageTagger(L, CLIP_DIM, CFG['head_hidden'], CFG['dropout'], SHOT_PARTS).to(device)
n_head = sum(p.numel() for p in model.parameters())
print(f'no BERT; head params {n_head / 1e6:.2f}M')''',
}

INFO = {
    'text': dict(out='train_text_only.ipynb', suffix='-textonly', prefix='text-only-bert'),
    'image': dict(out='train_image_only.ipynb', suffix='-imageonly', prefix='image-only-clip'),
}

# Markdown cells that describe the fused model are replaced; all other markdown is copied from train_fusion.ipynb.
GENERATED_NOTE = ('> Generated from `train_fusion.ipynb` by `make_unimodal_notebooks.py`. Everything except the model '
                  'and loss should stay identical to the fused notebook, so make changes there and regenerate.')

TRAIN_MD = '''## 8. Train

The training loop, with plain binary cross-entropy on the single head. The model is checked on the validation set
every 500 steps and at the end of each epoch, and whenever its validation mAP improves, that checkpoint is saved as
`best.pt`. Training stops early after 2 epochs without improvement.

At the end of each epoch the full training state is saved to `last.pt`, so a stopped run can be resumed;
`./stop_training.sh` saves it too before stopping.'''

EVAL_MD = '''## 10. Final evaluation

Reloads the best checkpoint and scores the validation and test sets. Each tag's yes/no threshold is chosen on
**validation** to maximize that tag's F1, then applied unchanged to **test**, so nothing is tuned on test data.
Results are reported with these tuned thresholds and with a plain 0.5 cutoff.

Saved to the run folder: `results.csv` (all metrics), `predictions.npz` (every validation and test probability, read
by `model_analysis.ipynb`), and `per_tag_test.csv` (each tag's test results for this model).'''

SAVE_MD = '''## 11. Save the model

Copies the best checkpoint to `models/{prefix}-<run>/` along with the tokenizer, label list, tuned thresholds, and a
`config.json` recording the settings and image encoder.{note} The large resume checkpoint `last.pt` is then deleted,
since a finished run doesn't need it.'''

MARKDOWN = {
    'text': {
        0: '''# Train the text-only baseline (BERT)

''' + GENERATED_NOTE + '''

Trains BERT on the description alone, so we can measure how much the images add to the fused model. Everything
matches the fused run (data, splits, settings, batch order, evaluation, and outputs) except the model: BERT's `[CLS]`
vector goes straight into the same MLP head the fused model uses, trained with plain binary cross-entropy and no
auxiliary heads.

**Running it:** `TRAIN_NB=train_text_only.ipynb ./run_training.sh`. Runs are saved as `runs/<timestamp>-textonly`.
`FUSION_CFG` settings, monitoring, and `./stop_training.sh` work the same as for the fused model.''',
        11: '''## 4. Model

BERT's `[CLS]` vector passes through a LayerNorm and then the same MLP head as the fused model (one hidden layer of
1,024 units). There are no image inputs and no auxiliary heads. The image features are still loaded, but ignored, so
that the rest of the notebook stays identical to the fused one.''',
        26: SAVE_MD.replace('{prefix}', 'text-only-bert').replace('{note}', ''),
    },
    'image': {
        0: '''# Train the image-only baseline

''' + GENERATED_NOTE + '''

Trains on the frozen image features alone (no text and no BERT), to see how far the images get on their own.
Everything matches the fused run (data, splits, settings, batch order, evaluation, and outputs) except the model: the
header and pooled screenshot features go straight into the same MLP head the fused model uses, trained with plain
binary cross-entropy and no auxiliary heads.

**Running it:** `TRAIN_NB=train_image_only.ipynb ./run_training.sh`. Runs are saved as `runs/<timestamp>-imageonly`.
Encoder and pooling variants work as for the fused model, e.g. `FUSION_CFG='{"image_emb": "siglip2_vitb16_naflex256"}'`
or `FUSION_CFG='{"image_pool": "mean"}'`. Monitoring and `./stop_training.sh` work the same too.''',
        11: '''## 4. Model

The header and pooled screenshot features each pass through a LayerNorm, as in the fused model, then the same MLP head
(one hidden layer of 1,024 units). There's no text input and no BERT, so training takes under a minute. The text is
still tokenized, but ignored, so that the rest of the notebook stays identical to the fused one.''',
        26: SAVE_MD.replace('{prefix}', 'image-only-clip').replace(
            '{note}', ' The folder name says `clip` even when SigLIP 2 features are used; `config.json` has the real encoder.'),
    },
}
for _md in MARKDOWN.values():
    _md.update({19: TRAIN_MD, 23: EVAL_MD})
# Expected start of each replaced cell in train_fusion.ipynb, so a reordered notebook fails loudly
MD_HEADINGS = {0: '# Train the', 11: '## 4. Model', 19: '## 8. Train', 23: '## 10. Final evaluation', 26: '## 11. Save'}


def build(kind):
    I = INFO[kind]
    nb = nbformat.read(SRC, 4)
    c = nb.cells
    assert len(c) == 28 and 'class FusionTagger' in c[12].source and 'def plot_curves' in c[16].source, \
        'train_fusion.ipynb layout changed; update make_unimodal_notebooks.py'

    for i, text in MARKDOWN[kind].items():
        assert c[i].cell_type == 'markdown' and c[i].source.startswith(MD_HEADINGS[i]), \
            f'train_fusion.ipynb cell {i} is not the expected "{MD_HEADINGS[i]}" section; update make_unimodal_notebooks.py'
        c[i].source = text

    s = c[1].source
    # The baselines share the fused notebook's defaults (top-100 data, 5 epochs, CLIP, mean+max); only the model differs.
    s = sub(s, "    aux_weight=0.3,           # 0 disables the text-only / image-only auxiliary losses\n",
            f"    modality='{kind}',{' ' * (17 - len(kind))}# single-modality baseline (no auxiliary heads); fixed for this notebook\n")
    s = sub(s, "    RUN_NAME = os.environ.get('FUSION_RUN_NAME') or datetime.datetime.now().strftime('%Y%m%d-%H%M%S')\n",
            "    RUN_NAME = os.environ.get('FUSION_RUN_NAME') or datetime.datetime.now().strftime('%Y%m%d-%H%M%S')\n"
            f"    RUN_NAME += '{I['suffix']}'\n")
    s = sub(s, "f'models/fusion-bert-clip-{RUN_NAME}'", f"f'models/{I['prefix']}-{{RUN_NAME}}'")
    s = sub(s, r'''/last.pt"}}\'')''', r'''/last.pt"}}\' TRAIN_NB=''' + I['out'] + "')")
    s = sub(s, "os.makedirs(RUN_DIR, exist_ok=True)\n",
            f"assert CFG['modality'] == '{kind}', 'this notebook only trains the {kind}-only model'\n"
            "os.makedirs(RUN_DIR, exist_ok=True)\n")
    c[1].source = s

    c[12].source = MODEL[kind]
    c[16].source = PLOT

    s = c[20].source
    s = sub(s, "improved = m['fused']['mAP'] > state['best_map']", "improved = m[MAIN]['mAP'] > state['best_map']")
    s = sub(s, "state.update(best_map=m['fused']['mAP'],", "state.update(best_map=m[MAIN]['mAP'],")
    i = s.index('    print(f"[eval]')
    j = s.index('\n', s.index('{verdict}")', i))
    s = s[:i] + ('    print(f"[eval] step {state[\'step\']} ep {rec[\'epoch\']:.2f} | val loss {losses[MAIN]:.4f} | '
                 'mAP {MAIN} {m[MAIN][\'mAP\']:.4f} | {verdict}")') + s[j:]
    s = sub(s, "f\"{CFG['epochs']} epochs x {steps_per_epoch} steps, aux_weight {CFG['aux_weight']}, max_shots {CFG['max_shots']}\"",
            "f\"{MAIN}-only baseline | {CFG['epochs']} epochs x {steps_per_epoch} steps, max_shots {CFG['max_shots']}\"")
    s = sub(s, "loss = losses['fused'] + CFG['aux_weight'] * (losses['text'] + losses['image'])",
            "loss = losses[MAIN]   # single head, plain BCE (no auxiliary losses)")
    s = sub(s, "vl = f\"{last_val['loss_fused']:.4f} / mAP {last_val['mAP_fused']:.4f}\" if last_val else 'n/a'",
            "vl = f\"{last_val['loss_' + MAIN]:.4f} / mAP {last_val['mAP_' + MAIN]:.4f}\" if last_val else 'n/a'")
    s = sub(s, "f\"train loss fused {avg['fused']:.4f} (text {avg['text']:.4f}, image {avg['image']:.4f})\\n\"",
            "f\"train loss {MAIN} {avg[MAIN]:.4f}\\n\"")
    s = sub(s, "notify(f'Epoch {epoch + 1}/{CFG[\"epochs\"]}: val mAP {last_val[\"mAP_fused\"]:.4f}',",
            "notify(f'Epoch {epoch + 1}/{CFG[\"epochs\"]}: {MAIN}-only val mAP {last_val[\"mAP_\" + MAIN]:.4f}',")
    s = sub(s, "f\"fused {last_val['mAP_fused']:.4f} | text {last_val['mAP_text']:.4f} | image {last_val['mAP_image']:.4f}\\n\"\n"
               "               f\"val loss {last_val['loss_fused']:.4f} | macro F1 {last_val['f1_macro_fused']:.3f}\\n\"",
            "f\"val loss {last_val['loss_' + MAIN]:.4f} | macro F1 {last_val['f1_macro_' + MAIN]:.3f}\\n\"")
    s = sub(s, "resume_cmd = \"FUSION_CFG='\" + json.dumps({'resume': f'{RUN_DIR}/last.pt'}) + \"' ./run_training.sh\"",
            f"resume_cmd = \"FUSION_CFG='\" + json.dumps({{'resume': f'{{RUN_DIR}}/last.pt'}}) + \"' TRAIN_NB={I['out']} ./run_training.sh\"")
    c[20].source = s

    s = c[25].source
    s = sub(s, "# Per-tag test results for the fused head (tuned thresholds)", "# Per-tag test results (tuned thresholds)")
    s = sub(s, "test_p['fused']", "test_p[MAIN]", count=2)
    s = sub(s, "thresholds['fused']", "thresholds[MAIN]", count=2)
    c[25].source = s

    s = c[27].source
    s = sub(s, "SAVE_DIR = f'models/fusion-bert-clip-{RUN_NAME}'", f"SAVE_DIR = f'models/{I['prefix']}-{{RUN_NAME}}'")
    s = sub(s, "thresholds['fused']", "thresholds[MAIN]")
    s = sub(s, "r = results.loc[('fused', 'test', 'tuned')]", "r = results.loc[(MAIN, 'test', 'tuned')]")
    s = sub(s, "notify(f'Training done: test mAP {r[\"mAP\"]:.4f}',",
            "notify(f'Training done ({MAIN}-only): test mAP {r[\"mAP\"]:.4f}',")
    s = sub(s, "f\"test (tuned): micro F1 {r['f1_micro']:.3f}, macro F1 {r['f1_macro']:.3f}\\n\"\n"
               "       f\"text-only test mAP {results.loc[('text', 'test', 'tuned'), 'mAP']:.4f}, image-only {results.loc[('image', 'test', 'tuned'), 'mAP']:.4f}\",",
            "f\"test (tuned): micro F1 {r['f1_micro']:.3f}, macro F1 {r['f1_macro']:.3f}\",")
    c[27].source = s

    # sanity: valid Python, and no leftover references to the fused model's heads or aux loss
    for k, cell in enumerate(c):
        if cell.cell_type != 'code':
            continue
        ast.parse(cell.source)
        for bad in ["'fused'", '"fused"', '_fused', 'aux_weight', 'FusionTagger(', "losses['text']", "losses['image']",
                    "m['text']", "m['image']", "avg['text']", "avg['image']", "mAP_text", "mAP_image"]:
            assert bad not in cell.source, f'cell {k} still contains {bad}'
    for cell in c:
        if cell.cell_type == 'code':
            cell.outputs, cell.execution_count = [], None
    return nb


if __name__ == '__main__':
    force = '--force' in sys.argv
    for kind in ['text', 'image']:
        out = INFO[kind]['out']
        if os.path.exists(out) and not force:
            raise SystemExit(f'{out} exists; pass --force to regenerate it')
        nbformat.write(build(kind), out)
        print('wrote', out)
