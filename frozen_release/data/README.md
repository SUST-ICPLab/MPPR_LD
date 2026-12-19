# Data availability and expected layout

No medical images or patient-level tables are included in this public code package.

The study used neonatal ADC/HIE MRI data, including BONBID-HIE under its applicable access terms. Obtain each dataset from its official custodian and comply with its license, data-use agreement, ethics approval, and institutional security requirements.

The original code expects a project-local layout similar to:

```text
<PROJECT_ROOT>/
  data-new/
    BONBID_HIE/
      metadata.csv
      images/
      lesion_masks/
```

Do not commit `metadata.csv`, subject split tables, image hashes, NIfTI/DICOM files, or derived patient-level manifests to a public repository without a documented governance review. The released protocols describe expected fields and frozen split counts; researchers should construct their own local manifests.

The locked BONBID test set must not be reused for tuning. Step21 supplemental analysis uses train/validation only.
