# Visualization modes

Implemented in the current app:

- **Slices** — 16 cross-attention planes stacked along Z, sized by feature resolution.
- **Explode** — the same 16 planes as an 8 × 2 labelled contact sheet at equal size.
- **Cloud** — PCA/SOM neuron cloud.

## Volume lenses

- **Concept** — one prompt token's per-layer attention.
- **Delta** — `edited − original` attention after a steer; cyan positive, amber negative.
- **Entropy** — per-site entropy over prompt tokens; diffuse vs focused regions.

**Routes** connects the selected token's attention centroid through all 16 layers. **Sheet** opens a
large 4 × 4 layer contact sheet; **Heads** opens per-head maps for the selected layer when the
optional heads model is installed.

## Render overlays

- **Concept** — one token's spatial attention heatmap.
- **Dominant token** — categorical color of the winning token at each site.
- **Entropy** — attention uncertainty.
- **Probe site** — click the render to inspect that location in the inspector.

## Analysis panels

- **Layer profile** — selected token's mean attention per layer, original vs edited.
- **Site inspector** — token distribution at a clicked site, plus its per-layer attention profile.
- **Token × layer** — mean attention matrix.
- **Co-activation** — token × token spatial similarity.
- **Layer contact sheet** — all 16 layers, large.
- **Head contact sheet** — all heads of the selected layer (requires the heads model).

## Possible next work

- **Cross-layer consistency** — per-site agreement/variance across layers.
- **Token ablation** — actual output-change percentages from removing each token and re-running the
  UNet; causal but ~17 extra passes.
- **Head comparison** — rank heads by specialization or agreement for a selected concept.
- **Route aggregation** — overlay multiple tokens' centroid paths at once.
- **3D delta/entropy in the SOM cloud** — color the neuron cloud by the same lens.
