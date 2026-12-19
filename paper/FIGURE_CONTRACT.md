# Figure contract

Backend: Python/Matplotlib. No target journal specified. Double-column width 183 mm; 7 pt body, >=5 pt every glyph. Editable PDF/SVG and 400-dpi PNG; source CSV, full scripts, alignment JSON and PDF text/collision audits.

Figure 1 question: Does the accepted repair improve boundary fidelity and generated boundary shape in the closed adaptation audit, beyond the frozen baseline and matched control?
Claim: Boundary fidelity improves against both controls, with a smaller generated ASD improvement; this is internal source-assisted engineering evidence.
Archetype: quantitative grid. a: paired per-case boundary L1 for B0, matched control, repair (primary evidence,12 cases). b: per-source generated ASD change against B0 for both seeds (transfer and repeatability). c: paired global error change (off-target fidelity guard). All case observations; seeds shown separately, not pooled. No hypothesis tests/p-values; median annotations only where clear; raw observations convey heterogeneity.

Figure 2 question: What is preserved and what is lost?
Claim: Lesion-region response is unchanged, whole-image two-variant diversity is retained near96%, but editable-band diversity declines. a: whole/band diversity per source (loss boundary, primary export seed); b: lesion/outside condition-response ratios for both seeds (protected semantics guard). All audit sources,12 per panel; no independent full distribution claim.

Figure 3 question: Where do changes appear spatially?
Claim: The bounded repair changes permitted boundary regions while preserving protected voxels.
Archetype: image plate. Select the audit case nearest median paired boundary relative improvement for primary seed (tie by pseudonym). Show source normalized MRI, baseline/final paired reconstruction and baseline/final lesion-v0 generation, plus absolute change. Choose maximal lesion-area slice, ties lowest index; retain full field of view, fixed grayscale[-1,1], fixed difference[0,.15]. Generated images are conditioned outputs, not paired targets. Work-grid scale in voxels only; no anatomical orientation/scanner coordinate claim. Complete contact sheets cover all56cases×4existing variants, both models and all3center planes, plus maximal-lesion-plane coverage.

Supplement: tune data and full negative trial record stay available as source data; no selective omission of failed trials or merging tune with audit. All56 cases are historically foundation training cases. Frozen generator/AE unchanged. Independent automatic evaluation operator is not expert anatomy. No new downstream segmentation evidence.

QA: align final axes at1.5pt; no tolerance weakening. Collision failures fixed and warnings reviewed. Source validation and >=5pt PDF text audit. Inspect final plots/image panels. Conditioning masks are not predicted lesion ground truth.
