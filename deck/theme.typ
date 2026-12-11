// make-deck theme: light 16:9 slides. ALL layout lives here; slides.typ only supplies content.
// Colours and font come from palette.typ. Do not hard-code hex here.
//
// Content area: 11.93in wide x about 5.2in tall below the title. Two-column widths (gutter 0.45in):
//   ratio 5:7 -> 4.8in | 6.7in    4:8 -> 3.8in | 7.7in    6:6 -> 5.7in | 5.7in
// Generate figures at the width of the column they go in, so their font sizes are the sizes seen on the slide.

#import "palette.typ": *

#let footer-text = state("footer-text", [])

#let setup(footer: [], body) = {
  footer-text.update(footer)
  set page(
    width: 13.333in,
    height: 7.5in,
    margin: (x: 0.7in, top: 0.55in, bottom: 0.6in),
    fill: white,
    footer: context {
      let n = counter(page).get().first()
      if n > 1 {
        set text(size: 14pt, fill: muted)
        line(length: 100%, stroke: 0.6pt + rule-c)
        v(-4pt)
        grid(
          columns: (1fr, auto),
          footer-text.get(), [#n / #counter(page).final().first()],
        )
      }
    },
  )
  set text(font: fonts, size: 20pt, fill: ink)
  set par(leading: 0.55em)
  set list(marker: text(fill: accent, size: 0.9em)[■], indent: 0.1em, body-indent: 0.6em, spacing: 0.85em)
  set enum(indent: 0.1em, body-indent: 0.6em, spacing: 0.85em, numbering: n => text(fill: accent, weight: "bold")[#n.])
  show strong: set text(fill: primary, weight: "bold")
  set table(stroke: none)
  body
}

// Standard content slide: title (a claim) + accent rule + body, vertically centred.
#let slide(title: none, body) = {
  pagebreak(weak: true)
  if title != none {
    block(below: 0.15in)[
      #set text(size: 30pt, weight: "bold", fill: primary)
      #title
    ]
    block(above: 0pt, below: 0.2in, line(length: 1.2in, stroke: 3pt + accent))
  }
  block(width: 100%, height: 1fr, align(horizon, body))
}

// Title slide (no footer).
#let title-slide(title: [], subtitle: [], author: [], affiliation: []) = {
  pagebreak(weak: true)
  set page(fill: white, margin: 0pt, footer: none)
  block(width: 100%, height: 100%,
    pad(x: 1.0in, y: 0in, align(horizon)[
      #text(size: 44pt, weight: "bold", fill: primary, title)
      #v(0.1in)
      #line(length: 1.6in, stroke: 4pt + accent)
      #v(0.15in)
      #text(size: 24pt, fill: ink, subtitle)
      #v(0.6in)
      #text(size: 20pt, weight: "bold", author) \
      #text(size: 17pt, fill: muted, affiliation)
    ]),
  )
}

// Text column + visual column.
#let two-col(left, right, ratio: (5fr, 7fr), gutter: 0.45in) = grid(
  columns: ratio,
  column-gutter: gutter,
  align: (horizon, horizon),
  left, right,
)

// Figure from figures/ (path relative to this file). Regenerate figures with ../slide_figures.ipynb.
#let fig(name, width: 100%, height: auto) = align(center, image("figures/" + name, width: width, height: height))

// Small muted note (source, caveat). 14 pt is the floor; never go smaller.
#let note(body) = text(size: 14pt, fill: muted, body)

// Highlighted inline text: the ONE thing per slide the viewer should notice.
#let hl(body) = text(fill: accent, weight: "bold", body)

// Callout panel.
#let panel(body, fill: tint, edge: primary) = block(
  width: 100%,
  fill: fill,
  inset: (x: 16pt, y: 12pt),
  radius: 4pt,
  stroke: (left: 4pt + edge),
  body,
)

// Large number + label (headline results).
#let stat(value, label, color: primary) = align(center)[
  #text(size: 40pt, weight: "bold", fill: color, value) \
  #v(-0.3em)
  #text(size: 16pt, fill: muted, label)
]

// Diagram pieces (pipelines, architectures). Use inside grid/stack; never place by coordinates.
#let box-c(body, fill: tint, stroke: primary, w: 100%) = rect(
  width: w, inset: (x: 12pt, y: 10pt), radius: 5pt, fill: fill, stroke: 1.2pt + stroke,
  align(center + horizon, body),
)
#let box-hl(body, w: 100%) = box-c(fill: accent-tint, stroke: accent, w: w, body)
#let arrow-r = align(center + horizon, text(size: 26pt, fill: accent)[→])
#let arrow-d = align(center, text(size: 22pt, fill: accent)[↓])

// Horizontal flow: flow(box-c[A], box-c[B], box-hl[C]) -> A → B → C with equal-width boxes.
#let flow(..items) = {
  let xs = items.pos()
  let cells = ()
  for (i, x) in xs.enumerate() {
    if i > 0 { cells.push(arrow-r) }
    cells.push(x)
  }
  grid(
    columns: xs.enumerate().map(((i, _)) => if i == 0 { (1fr,) } else { (auto, 1fr) }).flatten(),
    column-gutter: 14pt,
    align: horizon,
    ..cells,
  )
}

// Results table: header row in primary, light rules, optional highlighted row (0-based, body rows).
// data-table(("Model", "Acc", "F1"), (("MLP", "0.672", "0.659"), ("Random", "0.096", "0.095")), hl-row: 0)
#let data-table(header, rows, hl-row: none, align-cols: auto, size: 18pt) = {
  set text(size: size)
  let n = header.len()
  table(
    columns: (1fr,) + (auto,) * (n - 1),
    align: if align-cols == auto { (left,) + (right,) * (n - 1) } else { align-cols },
    inset: (x: 12pt, y: 8pt),
    fill: (_, y) => if y == 0 { primary } else if hl-row != none and y == hl-row + 1 { accent-tint } else { none },
    stroke: (_, y) => (bottom: 0.6pt + rule-c),
    ..header.map(h => text(fill: white, weight: "bold", h)),
    ..rows.enumerate().map(((i, r)) => r.map(c => if hl-row == i { text(weight: "bold", c) } else { c })).flatten(),
  )
}

// Tag chip for example-prediction cards: kind "ok" (correct), "fp" (wrong), "miss" (missed).
#let chip(kind, body) = {
  let (fg, bg, mark) = if kind == "ok" { (primary, tint, "✓") } else if kind == "fp" { (accent, accent-tint, "✗") } else { (muted, white, "○") }
  box(inset: (x: 6pt, y: 3pt), outset: (y: 2pt), radius: 3pt, fill: bg, stroke: 0.8pt + fg,
    text(size: 15pt, fill: fg)[#mark #body])
}
