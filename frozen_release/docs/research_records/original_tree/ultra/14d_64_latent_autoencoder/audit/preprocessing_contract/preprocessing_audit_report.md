# Step14D Preprocessing Contract Audit

- Cases: 82
- Split counts: {'test': 16, 'train': 56, 'val': 10}
- Expected processed spacing: 1x1x1
- Clean cases: 82
- Image/mask affine matches: 82/82
- Isotropic 64 latent allowed by structural checks: True

## Actual distributions

- Shapes: {'128x128x128': 82}
- Spacings: {'1x1x1': 82}
- Axis codes: {'RAS': 82}
- Flags: {}

## Interpretation

Proceed to isotropic 64^3 latent training only when all processed images are 128^3 with a common axis convention and image/mask affines match. Absolute ADC unit harmonization requires a separate domain audit; percentile normalization does not preserve physical ADC scale.
