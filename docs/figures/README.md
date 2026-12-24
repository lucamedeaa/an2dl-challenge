# Ensemble architecture figures

The two SVG figures are generated from [`ensemble_architectures.tex`](ensemble_architectures.tex), a standalone LaTeX/TikZ document. Each 3D block represents one independently trained fold-specific student checkpoint, not an internal network layer. The diagrams describe the inference architecture documented in [the methodology](../methodology.md#final-system).

## Regenerate

Install Tectonic and Poppler (for `pdftocairo`). From the repository root:

```bash
cd docs/figures
build_dir=$(mktemp -d)
tectonic --untrusted --outdir "$build_dir" ensemble_architectures.tex
pdftocairo -f 1 -l 1 -svg "$build_dir/ensemble_architectures.pdf" ensemble-r2-geometric.svg
pdftocairo -f 2 -l 2 -svg "$build_dir/ensemble_architectures.pdf" ensemble-r1-r2-arithmetic.svg
rm -r "$build_dir"
```

Alternatively, compile the source in Overleaf with pdfLaTeX, download the two-page PDF, and run the same `pdftocairo` commands against it. TeX and Poppler versions may change the SVG serialization without changing the displayed architecture. No competition images, model weights, or training data are required.
