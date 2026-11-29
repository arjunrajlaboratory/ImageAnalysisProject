# Hotspot Regions follow-ups

**Status:** Open · **Priority:** Medium · **Related PR:** [#184](https://github.com/arjunrajlaboratory/ImageAnalysisProject/pull/184)

Work deferred from the first version of `workers/annotations/hotspot_regions`
(spec: NimbusImage `codebaseDocumentation/HOTSPOT_REGIONS_WORKER.md`), found
in review.

## 1. A minimum-cells control in property mode

The support mask (spec §4.1 step 5) admits a grid cell backed by half of one
cell's kernel peak, so a single isolated cell becomes its own disc of
"tissue" whose `Mean` is that cell's value. In a null test with scattered
cells outside the tissue body, those discs were 40% of the tissue area and
filled a `Top percent 5` selection with one-member regions. Options: require
an effective cell count (`(ΣK)² / ΣK² ≥ k`) in the support, or add a
`Min cells per region` field applied to member counts. Changes the spec's
support definition, so agree it in the spec first.

## 2. Per-position percentiles

Percent and band thresholds use percentiles pooled over every XY/Z/Time (the
map contract, §5.8, stores one set). When XY positions are different samples,
"top 20% of tissue" is a global ranking. A per-location option would need
per-location percentiles in the map metadata and in the Map Layers palette.

## 3. Stream grids when no pooled statistic is needed

A regions-only run with `Value at least` / `Value at most` still keeps every
location's grid in memory and computes pooled percentiles it does not use.
At the 4096² cap, 512 locations would hold 32 GiB of float32 grids. Process
and release each location's grid when neither the threshold nor a saved map
needs the pool.

## 4. A client method for bulk tag updates

The spec asks for `updateMultipleAnnotations` in `annotation_client`
(NimbusImage repo); the worker calls `PUT upenn_annotation/multiple` through
`gc.put` directly. Add the client method and switch to it.

## 5. µm spelling aliases in the shared units helper

`hotspot.radius_to_pixels` accepts `um`, `μm` (Greek mu) and `micron(s)` as
`µm` through a local table; `annotation_utilities.units.convert_units` does
not. Move the aliases into the shared helper (with a test) so every worker
reads pixel sizes the same way.

## 6. Split `compute()`

`compute()` holds both modes' region finding and every write. Extracting
`_property_regions`, `_proximity_regions`, `_write_regions` and `_save_map`
would make the compute-then-write order visible and testable in isolation.
