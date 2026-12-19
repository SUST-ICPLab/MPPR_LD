# MPPR-LD implementation mapping

The manuscript name **mean-preserving projected residual latent diffusion (MPPR-LD)** refers to the proposed framework implemented in the frozen Step16C Stage2 route.

The source package uses the following internal names:

- Step16C Stage1 low16 conditional diffusion
- Step16C Stage2 Q-residual diffusion
- strict multiscale latent decomposition
- projected residual sampling with a zero-block-mean residual

The mapping is methodological rather than a claim that Step16C is a previously published model. MPPR-LD is introduced by the manuscript. The package does not claim a separate prior publication for the name MPPR-LD.

The relevant implementation is under:

```text
frozen_release/code/ultra/16c_multiscale_latent_diffusion/
```

The frozen source tree and its original checksums are retained under `frozen_release/`. This top-level mapping file does not rewrite the historical provenance records.
