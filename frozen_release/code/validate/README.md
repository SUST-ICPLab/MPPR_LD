# Validation Scripts

This folder stores read-only validation scripts for the research workflow.

## Validate Preprocessed Data

Run after Stage 2 preprocessing:

```bash
python code/validate/validate_preprocessed_data.py --data-root data-new
```

If your output is in `processed_data`:

```bash
python code/validate/validate_preprocessed_data.py --data-root processed_data
```

Default reports:

```text
reports/preprocess_validation/
  validation_report.md
  validation_summary.csv
  validation_masks.csv
  validation_issues.csv
  validation_summary.json
```
