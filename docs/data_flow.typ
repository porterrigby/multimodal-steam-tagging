// Data-flow diagram for the README. Uses the deck's colours and bundled font.
// Build from the repo root:
//   typst compile --root . --font-path deck/fonts --ignore-system-fonts docs/data_flow.typ docs/data_flow.svg
#import "../deck/palette.typ": *

#set page(width: auto, height: auto, margin: 16pt, fill: white)
#set text(font: fonts, size: 10pt, fill: ink)

// ---- Layout grid -------------------------------------------------------------------------------
#let H = 42pt                                   // node height
#let r(i) = 30pt + i * 70pt                     // row centres
#let c = (125pt, 375pt, 625pt, 875pt)           // column centres
#let mid = 500pt                                // centre of the main spine
#let top(x, y) = (x, y - H / 2)
#let bot(x, y) = (x, y + H / 2)

// ---- Node styles: external source, committed file, code, generated data ------------------------
#let styles = (
  ext: (fill: white, stroke: (paint: muted, thickness: 1pt, dash: "dashed")),
  repo: (fill: tint, stroke: 1pt + primary),
  code: (fill: accent-tint, stroke: 1.2pt + accent),
  data: (fill: white, stroke: 1pt + muted),
)

#let node(x, y, kind, title, note: none, w: 220pt) = place(dx: x - w / 2, dy: y - H / 2, rect(
  width: w, height: H, radius: 4pt, inset: (x: 6pt, y: 4pt),
  fill: styles.at(kind).fill, stroke: styles.at(kind).stroke,
  align(center + horizon, {
    text(size: 10.5pt, title)
    if note != none { linebreak(); text(size: 8.5pt, fill: muted, note) }
  }),
))

// ---- Edges: orthogonal polylines, arrowhead on the last segment ---------------------------------
#let edge-stroke(dash) = (paint: muted, thickness: 1.1pt, dash: dash)
#let wire(..ps, dash: none) = {
  let pts = ps.pos()
  for i in range(pts.len() - 1) { place(line(start: pts.at(i), end: pts.at(i + 1), stroke: edge-stroke(dash))) }
}
#let head(a, b) = {
  let (ax, ay) = a
  let (bx, by) = b
  let (k, w) = (7pt, 4pt)
  let pts = if ax == bx {
    let s = if by > ay { -k } else { k }
    ((bx - w, by + s), (bx + w, by + s), (bx, by))
  } else {
    let s = if bx > ax { -k } else { k }
    ((bx + s, by - w), (bx + s, by + w), (bx, by))
  }
  place(polygon(fill: muted, stroke: none, ..pts))
}
#let arrow(..ps, dash: none) = {
  let pts = ps.pos()
  wire(..pts, dash: dash)
  head(pts.at(-2), pts.at(-1))
}
#let edge-label(x, y, body) = place(dx: x, dy: y, text(size: 8.5pt, fill: muted, style: "italic", body))

#box(width: 1000pt, height: 955pt, {
  // ---- Sources ----
  node(c.at(0), r(0), "ext", "Hugging Face", note: "FronkonGames/steam-games-dataset (pinned)")
  node(c.at(1), r(0), "ext", "api.steamcmd.net", note: "Steam store tags")

  node(c.at(0), r(1), "code", "build_training_dataset.ipynb §1", note: "only if the file is missing")
  node(c.at(1), r(1), "code", "fetch_steam_tags.py", note: "only if the file is missing")
  node(c.at(3), r(1), "code", "generate_tag_mappings.ipynb", note: "made the top-100 mapping")

  node(c.at(0), r(2), "data", "data/filtered_en_games.parquet", note: "English games: text and image URLs")
  node(c.at(1), r(2), "repo", "data/steam_tag_lookup.csv.gz", note: "each game's tag ids (Oct 2026 snapshot)")
  node(c.at(2), r(2), "repo", "data/tagids_tags.csv", note: "tag id → tag name")
  node(c.at(3), r(2), "repo", "data/tag_mapping*.csv", note: "top-100 or hand-curated 113 labels")

  for i in (0, 1) {
    arrow(bot(c.at(i), r(0)), top(c.at(i), r(1)))
    arrow(bot(c.at(i), r(1)), top(c.at(i), r(2)))
  }
  arrow(bot(c.at(3), r(1)), top(c.at(3), r(2)))

  // all four inputs join on a bus into the dataset build
  let bus1 = r(2) + H / 2 + 14pt
  for x in c { wire(bot(x, r(2)), (x, bus1)) }
  wire((c.at(0), bus1), (c.at(3), bus1))
  arrow((mid, bus1), top(mid, r(3)))

  // ---- Dataset build and images ----
  node(mid, r(3), "code", "build_training_dataset.ipynb", note: "text, labels, splits, image list", w: 260pt)
  node(mid, r(4), "data", "data/training_top100/ and data/training/", note: "games.parquet · label_space.json · image_manifest.csv", w: 300pt)
  node(c.at(0), r(3) + 10pt, "code", "dataset_analysis.ipynb", note: "dataset stats, random-score baseline", w: 200pt)
  node(160pt, r(5), "ext", "Steam CDN", note: "header and screenshot images", w: 170pt)
  node(mid, r(5), "code", "fetch_images.py", note: "download, shrink to 224 px")
  node(mid, r(6), "data", "data/images/", note: "~1.1M WebP images")

  arrow(bot(mid, r(3)), top(mid, r(4)))
  arrow(bot(mid, r(4)), top(mid, r(5)))
  arrow((245pt, r(5)), (mid - 110pt, r(5)))
  arrow(bot(mid, r(5)), top(mid, r(6)))

  // second run of the build attaches the downloaded image paths
  arrow((mid + 110pt, r(6)), (720pt, r(6)), (720pt, r(3)), (mid + 130pt, r(3)), dash: "dashed")
  edge-label(728pt, r(4) + 26pt, [re-run the build to\ attach image paths])

  // dataset feeds the analysis notebook (up) and training (down the left side)
  wire((mid - 150pt, r(4)), (40pt, r(4)))
  arrow((c.at(0), r(4)), (c.at(0), r(3) + 10pt + H / 2))

  // ---- Embeddings ----
  node(c.at(1), r(7), "code", "compute_clip_embeddings.py", note: "frozen CLIP ViT-B/16")
  node(c.at(2), r(7), "code", "compute_siglip_embeddings.py", note: "frozen SigLIP 2 (optional)")
  node(c.at(1), r(8), "data", "data/clip/", note: "one embedding per image")
  node(c.at(2), r(8), "data", "data/embeddings/", note: "one embedding per image")

  let bus2 = r(6) + H / 2 + 14pt
  wire(bot(mid, r(6)), (mid, bus2))
  wire((c.at(1), bus2), (c.at(2), bus2))
  for i in (1, 2) {
    arrow((c.at(i), bus2), top(c.at(i), r(7)))
    arrow(bot(c.at(i), r(7)), top(c.at(i), r(8)))
  }

  // ---- Training ----
  node(mid, r(9), "code", "run_training.sh", note: "train_fusion · train_text_only · train_image_only (.ipynb)", w: 340pt)
  node(mid, r(10), "data", "runs/<run>/ and models/", note: "metrics, results, predictions, checkpoints", w: 300pt)

  let bus3 = r(8) + H / 2 + 14pt
  for i in (1, 2) { wire(bot(c.at(i), r(8)), (c.at(i), bus3)) }
  wire((c.at(1), bus3), (c.at(2), bus3))
  arrow((mid, bus3), top(mid, r(9)))
  arrow((40pt, r(4)), (40pt, r(9)), (mid - 170pt, r(9)))
  arrow(bot(mid, r(9)), top(mid, r(10)))

  // ---- Analysis and slides ----
  node(c.at(1), r(11), "code", "model_analysis.ipynb", note: "compare runs; per-tag and per-game analysis")
  node(c.at(2), r(11), "code", "slide_figures.ipynb", note: "deck charts (also reads data/)")
  node(c.at(1), r(12), "data", "figures/model_analysis/", note: "figures, tables, summary.txt")
  node(c.at(2), r(12), "data", "deck/figures/", note: "used by deck/ (make → slides.pdf)")

  let bus4 = r(10) + H / 2 + 14pt
  wire(bot(mid, r(10)), (mid, bus4))
  wire((c.at(1), bus4), (c.at(2), bus4))
  for i in (1, 2) {
    arrow((c.at(i), bus4), top(c.at(i), r(11)))
    arrow(bot(c.at(i), r(11)), top(c.at(i), r(12)))
  }

  // ---- Legend ----
  let ly = r(13) + 4pt
  let legend = (("ext", "external source (downloaded)"), ("repo", "committed in this repo"),
                ("code", "script or notebook"), ("data", "generated data"))
  for (i, (kind, label)) in legend.enumerate() {
    let x = 30pt + i * 245pt
    place(dx: x, dy: ly - 9pt, rect(width: 28pt, height: 18pt, radius: 3pt,
      fill: styles.at(kind).fill, stroke: styles.at(kind).stroke))
    place(dx: x + 36pt, dy: ly - 6pt, text(size: 9.5pt, label))
  }
})
