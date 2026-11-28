# Visualization roadmap

Current volume modes:

- **Slices** — the 16 cross-attention planes stacked along Z, sized by feature resolution
  (64² → 8² → 64²).
- **Explode** — the same 16 planes as an 8 × 2 labelled contact sheet, equal display size,
  for direct layer-to-layer comparison.
- **Cloud** — the PCA/SOM neuron cloud.

Candidate additions, roughly ordered by value for the project.

## 1. Layer profile for the selected token

A compact bar chart of the selected token's mean attention at each of the 16 layers, with a second
bar for the steered render. Answers "which layers does this concept use, and which layers did the
edit change?" Uses data already in `LayerProbe.attn`; no model change.

## 2. Concept route

For the selected token, compute the attention centroid at every layer and connect the centroids
through the volume. In **Slices** the route moves through depth; in **Explode** it connects the
corresponding frames. Reveals whether a concept stays in one region or migrates across depth.
Uses existing attention maps; medium effort.

## 3. Dominant-token map

A 2D overlay where each spatial site is colored by the prompt token with the largest attention at
that site, instead of showing one concept at a time. Gives a categorical "which concept owns this
region?" map and makes prompt competition visible. Medium effort.

## 4. Attention delta volume

For a steered render, show `edited - original` per layer as a signed volume (cyan = increased,
amber = decreased). This is the attention analogue of the image **diff** toggle and directly shows
what a paint stroke changed. High value for steering, medium effort.

## 5. Site inspector

Click a spatial site to see its attention distribution over prompt tokens and layers, plus the
effect of the current steering mask at that site. Complements the existing token-first inspector
with a location-first view. Medium-high effort because it needs a new pick/lens UI.

## 6. Concept co-activation matrix

A token × token matrix of spatial attention similarity across layers. Highlights concepts that
compete for the same regions or move together (for example `snowy` / `cabin` / `pine`). Medium
effort; useful for prompt design.

## 7. Attention entropy map

Per-site entropy over prompt tokens, shown as an overlay or volume. Low entropy means a site is
committed to one concept; high entropy means several concepts compete. Useful for finding ambiguous
regions and for interpreting steering failures. Medium effort.

## 8. Large 2D contact sheet

A DOM/canvas version of **Explode** with larger labels, per-frame hover, and a selected-layer
outline. Complements the 3D contact sheet on narrow screens. Low-medium effort.

## Later: per-head probes

The current graph exposes head-averaged attention. Adding per-head `attn` outputs would enable head
specialization views (small multiples per head, head agreement), but requires re-exporting the
probed UNet and enlarging the probe payload.

---

Recommended next batch: **layer profile + concept route + attention delta volume**. Together they
answer where a concept lives, how it moves through depth, and what steering actually changed.
