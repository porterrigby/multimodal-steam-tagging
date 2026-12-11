# Build the slide deck. Needs only typst (https://typst.app/open-source, or `cargo install typst-cli`).
# Fonts come from fonts/ so every machine renders the same layout.
TYPST_FLAGS = --font-path fonts --ignore-system-fonts
SOURCES = slides.typ theme.typ palette.typ $(wildcard figures/* figures/examples/*)

.PHONY: all watch export clean

all: output/slides.pdf

output/slides.pdf: $(SOURCES)
	@mkdir -p output
	typst compile $(TYPST_FLAGS) slides.typ $@

# Live preview: rebuilds the PDF on every save (open output/slides.pdf in a viewer that auto-reloads)
watch:
	@mkdir -p output
	typst watch $(TYPST_FLAGS) slides.typ output/slides.pdf

# One SVG and one PNG per slide (old exports are removed first so deleted slides don't linger)
export: output/slides.pdf
	rm -f output/svg/*.svg output/png/*.png
	@mkdir -p output/svg output/png
	typst compile $(TYPST_FLAGS) slides.typ 'output/svg/slide-{0p}.svg'
	typst compile $(TYPST_FLAGS) --ppi 72 slides.typ 'output/png/slide-{0p}.png'

clean:
	rm -f output/slides.pdf
