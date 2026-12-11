#import "theme.typ": *

#show: setup.with(footer: [Multimodal Steam Tagging · Rigby & Swanson · CS533])

#let ex(name) = "examples/" + name

// 1 ─────────────────────────────────────────────
#title-slide(
  title: [Video Game Storefront Modeling: \ A Multimodal Approach to Tagging],
  subtitle: [Predicting Steam tags from a game's description and screenshots],
  author: [Porter Rigby, Mason Swanson],
  affiliation: [CS533 Intro to Data Science · Final presentation],
)

// 2 ─────────────────────────────────────────────
#slide(title: [Player tags help discovery, but they are slow and subjective])[
  #two-col(ratio: (5fr, 7fr))[
    - Steam has over 100,000 games; tags help players find them
    - Any player can apply any tag, so tags reflect player interpretation
    - But tags are noisy: is The Sims 4 an "Immersive Sim"?
    - #hl[Goal:] predict a game's tags from its description and screenshots
  ][
    #fig("pr_sims4_tags.png", height: 4.6in)
  ]
]

// 3 ─────────────────────────────────────────────
#slide(title: [At the progress report, the label set was the problem])[
  #two-col(ratio: (6fr, 6fr))[
    - Data: Steam games dataset + tags scraped per game (SteamCMD, SteamDB)
    - 443 tag IDs; k-means over LLM tag descriptions → 50 labels
    - Odd merges: BILLIARDS → GOLF; #hl[MINIGAMES on 76% of games]
    - Next steps: better labels, add vision, train longer
  ][
    #data-table(
      ("Text-only model", "F1 micro", "F1 macro"),
      (("ELECTRA-small", "0.631", "0.469"), ("DistilBERT", "0.652", "0.533"), ("Random (weighted)", "0.368", "0.206")),
    )
    #v(0.15in)
    #note[50 k-means labels · 80/20 split · 0.5 threshold · 10 epochs. \ 443 tag IDs, 433 of them with names.]
  ]
]

// 4 ─────────────────────────────────────────────
#slide(title: [113k games, 1.1M images, cached embeddings])[
  #set text(size: 17pt)
  #grid(
    columns: (1.7in, 0.35in, 1.9in, 0.35in, 1.9in, 0.35in, 1.7in, 0.35in, 1.7in),
    column-gutter: 10pt, row-gutter: 10pt, align: horizon,
    grid.cell(rowspan: 2, box-c[*Steam data* \ FronkonGames]),
    arrow-r,
    grid.cell(colspan: 3, box-c[*Label mapping* (443 tags → 100)]),
    arrow-r,
    grid.cell(rowspan: 2, box-c[*Dataset* \ + splits]),
    grid.cell(rowspan: 2, arrow-r),
    grid.cell(rowspan: 2, box-c[*Training* \ + analysis]),
    arrow-r,
    box-c[*Images* \ 224 px],
    arrow-r,
    box-hl[#text(weight: "bold", fill: accent)[Image \ Embeddings]],
    arrow-r,
  )
  #v(0.25in)
  #two-col(ratio: (6fr, 6fr))[
    #set text(size: 20pt)
    - 113,095 English games: title, description, header, screenshots
    - 1,113,402 images at 224 px
    - 80/10/10 Train/Val/Test Split
    - Image embeddings computed ahead of time
  ][
    #grid(columns: (1fr, 1fr), gutter: 8pt,
      image("figures/" + ex("1063980_ss_000.webp"), width: 100%),
      image("figures/" + ex("678970_ss_000.webp"), width: 100%),
      image("figures/" + ex("2601230_ss_000.webp"), width: 100%),
      image("figures/" + ex("1071870_ss_000.webp"), width: 100%),
    )
  ]
]

// 5 ─────────────────────────────────────────────
#slide(title: [Choosing learnable labels fixed the weakest predictions])[
  #two-col(ratio: (5fr, 7fr))[
    - Hand-curated 113 labels: sensible groups, but many rare ones
    - 25 labels below 0.3 AP, mostly rare; rarest has 33 games
    - Top-100: drop "meta" tags (INDIE, EARLY ACCESS, FREE TO PLAY…), keep most frequent
    - Top-100: every label ≥ 415 val/test examples; #hl[2 below 0.3 AP]
  ][
    #fig("fig_labelsets.svg")
    #align(right, note[Dashed line: AP = 0.3])
  ]
]

// 6 ─────────────────────────────────────────────
#slide(title: [The final dataset is a well-populated multi-label task])[
  #two-col(ratio: (5fr, 7fr))[
    - 111,892 games (99% kept), 100 labels, #hl[9.9 labels per game]
    - Train / val / test: 89,275 / 11,286 / 11,331
    - Median description 280 BERT tokens; 13.6% exceed BERT's 512 limit
  ][
    #fig("fig_prevalence.svg")
  ]
]

// 7 ─────────────────────────────────────────────
#slide(title: [Fine-tune BERT on the text, fuse frozen image features with an MLP])[
  #set text(size: 18pt)
  #grid(
    columns: (1.25fr, auto, 1.25fr, auto, 0.9fr, auto, 0.9fr),
    column-gutter: 10pt,
    align: horizon,
    stack(spacing: 12pt,
      box-c[*Description* \ up to 512 tokens],
      box-c[*Header image*],
      box-c[*Screenshots* (all)],
    ),
    arrow-r,
    stack(spacing: 12pt,
      box-c[BERT-base],
      box-c[CLIP ViT-B/16 \ embedding],
      box-c[CLIP embeddings \ mean + max pool],
    ),
    arrow-r,
    box-c[LayerNorm],
    arrow-r,
    stack(spacing: 12pt,
      box-hl[#text(weight: "bold", fill: accent)[Text-only head]],
      box-hl[#text(weight: "bold", fill: accent)[Fused head]],
      box-hl[#text(weight: "bold", fill: accent)[Image-only head]],
    )
  )
  #v(0.3in)
  #panel[#set text(size: 18pt); *Auxiliary heads:* separate text and an image heads to penalize leaning too much on one modality \
  *Baselines:* BERT → MLP head || image features → MLP head]
]

// 8 ─────────────────────────────────────────────
#slide(title: [Training setup and how we score models])[
  #two-col(ratio: (6fr, 6fr))[
    - AdamW (BERT 2e-5, Heads 1e-3), batchsize 32, 5 epochs
    - BCE with auxiliary loss \ (fused + 0.3*text + 0.3*image)
    - Per-tag thresholds tuned on validation split using argmax F1
    - Every model is scored on the same 11,331 test games
    - mAP as main evaluation metric
  ][
    #grid(
      columns: (1fr, 1fr), row-gutter: 0.45in,
      stat([5], [epochs]), stat([\~40 min], [one 24GB GPU]),
      stat([0.10], [random-score mAP], color: muted), stat([11,331], [test games]),
    )
  ]
]

// 9 ─────────────────────────────────────────────
#slide(title: [Test mAP 0.58, against 0.10 for random scores])[
  #two-col(ratio: (5fr, 7fr))[
    - Text + images (fused): 0.58 mAP
    - Text alone (BERT): 0.56 mAP
    - Images alone (CLIP): 0.48 mAP
    - Random scores: 0.10 mAP, the average tag prevalence
  ][
    #fig("fig_heads.svg")
    #align(right, note[Test set, 11,331 games, 100 tags.])
  ]
]

// 10 ────────────────────────────────────────────
#slide(title: [Images add +0.02 mAP over BERT alone, largest on how a game looks])[
  #two-col(ratio: (5fr, 7fr))[
    - Compared with BERT trained alone
    - Better on 79 of 100 tags
    - Biggest gains: pixel graphics, third person, hand-drawn, 3D, realistic
    - Small losses on some non-visual tags (procedural generation, magic, online co-op)
  ][
    #fig("fig_image_gain.svg")
    #align(right, note[Top 8 and bottom 4 of 100 tags.])
  ]
]

// 11 ────────────────────────────────────────────
#slide(title: [The image encoder barely matters once text is included])[
  #two-col(ratio: (5fr, 7fr))[
    - Images alone: SigLIP 2 beats CLIP by \~+0.01 mAP
    - Add text: that small increase shrinks to being meaningless
  ][
    #v(0.4in)
    #data-table(
      ("Test mAP", "CLIP", "SigLIP 2", "Gain"),
      (("Images only", "0.479", "0.488", "+0.009"), ("Text + images", "0.582", "0.583", "+0.001")),
      hl-row: 1, size: 22pt,
    )
  ]
]

// 12 ────────────────────────────────────────────
#slide(title: [Averaging screenshots carries the signal; max-pooling adds nothing])[
  #two-col(ratio: (5fr, 7fr))[
    - Mean only matches mean+max, with or without text
    - Max only is worse with images alone (−0.011)
    - Winner: #hl[mean pooling], although mean+max doesn't hurt
  ][
    #v(0.4in)
    #data-table(
      ("Test mAP", "Mean+max", "Mean", "Max"),
      (("Images only", "0.479", "0.478", "0.467"), ("Text + images", "0.582", "0.583", "0.581")),
      size: 22pt,
    )
    #v(0.2in)
    #note[Screenshot embeddings pooled per game; the header image is always included.]
  ]
]

// 13 ────────────────────────────────────────────
#slide(title: [Strong on distinctive genres, weak on vague style words])[
  #two-col(ratio: (5fr, 7fr))[
    - Best: VR 0.92, action 0.90, sexual content 0.90, visual novel 0.89
    - Worst: cartoon 0.24, PvE 0.30, stylized 0.31, old school 0.33
    - 13 tags above 0.8 AP; 2 below 0.3
    - Errors cluster in related tags: sandbox vs building, horror/gore
  ][
    #fig("fig_per_tag_ap.svg")
  ]
]

// 14 ────────────────────────────────────────────
#let card(app, name, f1, tags, missed) = grid(
  columns: (auto, auto, 1fr), column-gutter: 0.15in, align: (horizon, horizon, top),
  image("figures/" + ex(app + "_header.webp"), height: 1.45in),
  image("figures/" + ex(app + "_ss_001.webp"), height: 1.45in),
  [
    #text(size: 19pt, weight: "bold")[#name] #h(6pt) #text(size: 16pt, fill: muted)[per-game F1 #f1]
    #v(-0.1in)
    #set par(leading: 0.75em)
    #tags.map(((k, t)) => chip(k, t)).join(h(4pt))
    #if missed != () [ #h(4pt) #missed.map(t => chip("miss", t)).join(h(4pt)) ]
  ],
)
#slide(title: [Some "wrong" predictions are arguably reasonable])[
  #stack(spacing: 0.3in,
    card("1063980", [Hell Architect], [0.90],
      (("ok", "BUILDING"), ("ok", "SIMULATION"), ("ok", "STRATEGY"), ("ok", "SANDBOX"), ("ok", "MANAGEMENT"),
       ("ok", "2D"), ("ok", "RESOURCE MGMT"), ("ok", "COMEDY"), ("ok", "CARTOONY"), ("fp", "FUNNY"), ("fp", "CASUAL")), ()),
    card("2601230", [Cyber Control], [0.61],
      (("ok", "PUZZLE"), ("ok", "PUZZLE PLATFORMER"), ("ok", "PLATFORMER"), ("ok", "3D"), ("ok", "ADVENTURE"),
       ("ok", "FUTURISTIC"), ("ok", "LINEAR"), ("fp", "SCI-FI"), ("fp", "3D PLATFORMER"), ("fp", "THIRD PERSON"), ("fp", "ACTION")),
      ("ACTION-ADV.", "FEMALE PROT.", "COMBAT", "REALISTIC", "TOP-DOWN")),
  )
  #v(0.1in)
  #note[✓ correct · ✗ predicted but not tagged · ○ missed. Tagged COMEDY but not FUNNY; "set in a dystopian future" but not SCI-FI.]
]

// 15 ────────────────────────────────────────────
#slide(title: [Takeaways and next steps])[
  #two-col(ratio: (6fr, 6fr))[
    #text(weight: "bold", fill: primary)[Takeaways]
    - Higher quality, accurate label mappings give higher per-tag AP
    - #hl[Text carries most signal]\; images add about 2 mAP points overall, mostly improving visual tags
    - Vision encoder choice doesn't matter much when frozen
    - Max pooling doesn't contribute a meaningful learning signal
  ][
    #text(weight: "bold", fill: primary)[Limits]
    - BERT is limited to 512 tokens, so some of the descriptions get cut off
    - Images are center-cropped to 224x224, which may leave out useful info (e.g., HUDs)
    #v(0.1in)
    #text(weight: "bold", fill: primary)[Next]
    - Fine-tune a vision encoder alongside BERT
    - Alternative methods to fusing learned text and image embeddings
    - Explore longer-context text models
  ]
]

// 16 ── closing ────────────────────────────────
#slide(title: none)[
  #align(center + horizon)[
    #text(size: 54pt, weight: "bold", fill: primary)[Thank you]
    #v(0.1in)
    #line(length: 1.6in, stroke: 4pt + accent)
    #v(0.1in)
    #text(size: 30pt, fill: muted)[Questions?]
  ]
]

// 17 ── backups ──────────────────────────────────
#slide(title: [Backup: training converges by epoch 4–5])[
  #fig("fig_training.svg")
  #grid(columns: (1fr, 1fr), column-gutter: 0.45in,
    [- Validation loss flat from epoch 3; training loss keeps falling],
    [- Validation mAP nearly flat in epoch 5 for all three models],
  )
]

// 17
#slide(title: [Backup: per-tag thresholds trade precision for recall])[
  #two-col(ratio: (4fr, 8fr))[
    - Global 0.5: macro F1 0.505, precision 0.71, recall 0.50
    - Tuned on val: macro F1 0.567, precision 0.55, recall 0.68
    - Model then predicts about 12.2 tags per game vs 9.9 true
  ][
    #data-table(
      ("Threshold", "Macro F1", "Micro F1", "Precision", "Recall"),
      (("Global 0.5", "0.505", "0.590", "0.711", "0.504"), ("Tuned per tag", "0.567", "0.607", "0.551", "0.676")),
      hl-row: 1,
    )
    #v(0.15in)
    #note[Fused head, test set; thresholds chosen on validation.]
  ]
]

// 18
#slide(title: [Backup: per-game F1 averages 0.59, with a long low tail])[
  #fig("10_per_game.png")
  #grid(columns: (1fr, 1fr), column-gutter: 0.45in,
    [- Mean per-game F1 0.59, median 0.61],
    [- 0.6% of test games get F1 = 0; 11% get ≥ 0.8],
  )
]

// 19
#slide(title: [Backup: some labels are nested or near-duplicates])[
  #two-col(ratio: (4fr, 8fr))[
    - Strongly correlated pairs: sexual content / nudity, roguelike / roguelite
    - Candidates for merging in a future label set
  ][
    #fig("07_7_label_correlation.png", height: 5in)
  ]
]

// 20
#slide(title: [Backup: all runs])[
  #data-table(
    ("Model", "Labels", "Encoder", "Pooling", "Test mAP", "Macro F1"),
    (
      ("Text + images", "113 curated", "CLIP", "mean+max", "0.517", "0.500"),
      ("Text + images", "Top-100", "CLIP", "mean+max", "0.582", "0.567"),
      ("Text + images", "Top-100", "SigLIP 2", "mean+max", "0.583", "0.569"),
      ("Text + images", "Top-100", "CLIP", "mean", "0.583", "0.567"),
      ("Text + images", "Top-100", "CLIP", "max", "0.581", "0.566"),
      ("Text only (BERT)", "Top-100", "–", "–", "0.562", "0.550"),
      ("Images only", "Top-100", "CLIP", "mean+max", "0.479", "0.490"),
      ("Images only", "Top-100", "SigLIP 2", "mean+max", "0.488", "0.497"),
      ("Images only", "Top-100", "CLIP", "mean", "0.478", "0.489"),
      ("Images only", "Top-100", "CLIP", "max", "0.467", "0.480"),
    ),
    hl-row: 1, size: 15pt,
  )
  #v(0.1in)
  #note[Test set, tuned thresholds; highlighted: main run. Text-only / images-only runs use the main run's settings and head. All top-100 fused runs are within 0.0024 mAP; the 113-label run is not directly comparable.]
]
