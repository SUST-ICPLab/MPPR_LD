# INVALID: do not report these morphology results

The first morphology run used the obsolete AE foreground rule (`normalized > -0.95`).
It classified a median 99.948% of real volumes as foreground and therefore does not
represent anatomical support. Preserve this directory only as an audit trail.

The corrected analysis is `step21_morphology_topology_v2`. It reproduces the frozen
Step19B `processed_image_anatomical_support_hist4096_v1` contract and must match the
previously audited real-train support fractions within `1e-7`.
