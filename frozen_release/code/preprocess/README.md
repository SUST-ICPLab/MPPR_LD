# Stage 2: Image Preprocessing

This stage reads organized `.nii.gz` files from `data/` and writes preprocessed
model-ready files to `data-new/`.

Important: the script does not modify, delete, move, or rename files inside
`data/`. All outputs are written to a separate folder.

## Where To Edit Paths

Open:

```text
code/preprocess/preprocess_images.py
```

Then edit this top section when needed:

```python
DEFAULT_INPUT_ROOT = Path("data")
DEFAULT_OUTPUT_ROOT = Path("data-new")

PATH_REPLACEMENTS = {
    # "old path prefix": "new path prefix",
}
```

For example, if `metadata.csv` still contains old Windows paths:

```python
PATH_REPLACEMENTS = {
    "E:/organized_data": "data",
    "E:\\organized_data": "data",
}
```

## Dependencies

```bash
pip install nibabel scipy SimpleITK
```

`SimpleITK` is only required when using `--n4`.

## Dry Run

Check what will be processed without writing files:

```bash
python code/preprocess/preprocess_images.py --dry-run
```

## Small Test

Process one case first:

```bash
python code/preprocess/preprocess_images.py --limit 1
```

## Process All Three Datasets

```bash
python code/preprocess/preprocess_images.py --dataset all
```

Output:

```text
data-new/
  BONBID_HIE/
    images/
    lesion_masks/
    metadata.csv
  dHCP/
    images/
    tissue_masks/
    metadata.csv
  FeTA/
    images/
    tissue_masks/
    metadata.csv
  qc_report.csv
```

## Process One Dataset

```bash
python code/preprocess/preprocess_images.py --dataset BONBID_HIE
python code/preprocess/preprocess_images.py --dataset dHCP
python code/preprocess/preprocess_images.py --dataset FeTA
```

## dHCP Normal / Abnormal Split

If your input is split like this:

```text
data/
  normal/dHCP/metadata.csv
  abnormal/dHCP/metadata.csv
```

or like this:

```text
data/
  normal/metadata.csv
  abnormal/metadata.csv
```

Run only normal:

```bash
python code/preprocess/preprocess_images.py --layout dhcp_split --group normal
```

Run only abnormal:

```bash
python code/preprocess/preprocess_images.py --layout dhcp_split --group abnormal
```

Output:

```text
data-new/
  normal/dHCP/
    images/
    tissue_masks/
    metadata.csv
  abnormal/dHCP/
    images/
    tissue_masks/
    metadata.csv
  qc_report.csv
```

## Common Options

Patch-size output for limited GPU memory:

```bash
python code/preprocess/preprocess_images.py --target-shape 64 64 64
```

Min-max normalization:

```bash
python code/preprocess/preprocess_images.py --norm minmax
```

Enable N4 bias field correction:

```bash
python code/preprocess/preprocess_images.py --n4
```

Use a tissue mask for skull stripping:

```bash
python code/preprocess/preprocess_images.py --dataset FeTA --skull-strip mask
```

Use rough threshold skull stripping:

```bash
python code/preprocess/preprocess_images.py --skull-strip threshold
```

## Validate Outputs

Validation scripts are stored in `code/validate/`.

```bash
python code/validate/validate_preprocessed_data.py --data-root data-new
```

If the preprocessed output is in `processed_data`:

```bash
python code/validate/validate_preprocessed_data.py --data-root processed_data
```
