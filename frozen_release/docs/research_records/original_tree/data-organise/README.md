# Data format unification

This folder is for the first preprocessing step only: converting/copying files
into a unified `.nii.gz` layout and writing `metadata.csv`.

It does not perform orientation standardization, resampling, skull stripping,
N4 correction, intensity normalization, cropping, or padding.

## Expected raw data

Put original datasets under:

```text
dataset/
  BONBID-HIE/
  dHCP/
  FeTA/
```

The script can use the existing BONBID-HIE zip files and FeTA zip file. dHCP can
be placed as a folder of `.nii`, `.nii.gz`, `.mha`, or `.mhd` files.

## Output layout

```text
data/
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
```

## Install dependencies

```powershell
pip install nibabel SimpleITK
```

If your raw data contains DICOM folders, also install `dcm2niix` and call it
separately before running this script, or extend the script to point at each
DICOM series folder.

## Run

All datasets:

```powershell
python 整理数据格式\unify_dataset_format.py --dataset all
```

Only BONBID-HIE:

```powershell
python 整理数据格式\unify_dataset_format.py --dataset bonbid
```

Only FeTA:

```powershell
python 整理数据格式\unify_dataset_format.py --dataset feta
```

Only dHCP:

```powershell
python 整理数据格式\unify_dataset_format.py --dataset dhcp
```

Overwrite existing outputs:

```powershell
python 整理数据格式\unify_dataset_format.py --dataset all --overwrite
```

## Safe dHCP copy from F: to E:

Use this script when the raw dHCP dataset is on `F:\dhcp` and the organized
output should be written to `E:\organized_data`.

Dry run first:

```powershell
python "<PROJECT_ROOT>\code\data-organise\organize_dhcp_f_to_e_safe.py" --source-root F:\dhcp --out-root E:\organized_data --dry-run
```

Then copy:

```powershell
python "<PROJECT_ROOT>\code\data-organise\organize_dhcp_f_to_e_safe.py" --source-root F:\dhcp --out-root E:\organized_data
```

This script does not delete, move, rename, or modify anything under `F:\dhcp`.
The old `--delete-dhcp-source-after-copy` option has been disabled.

## Split existing E: dHCP data into normal and abnormal sets

Use this script when `E:\organized data dhcp` already contains:

```text
image/ or images/
normal/
abnormal/
```

It creates two copy-only dHCP-style datasets:

```text
E:\organized_data_dhcp_split\
  normal\dHCP\images\
  normal\dHCP\tissue_masks\
  normal\dHCP\metadata.csv
  abnormal\dHCP\images\
  abnormal\dHCP\tissue_masks\
  abnormal\dHCP\metadata.csv
```

Dry run first:

```powershell
python "<PROJECT_ROOT>\code\data-organise\organize_dhcp_normal_abnormal_sets.py" --dry-run
```

Then copy:

```powershell
python "<PROJECT_ROOT>\code\data-organise\organize_dhcp_normal_abnormal_sets.py"
```

If your folder name is different, pass it explicitly:

```powershell
python "<PROJECT_ROOT>\code\data-organise\organize_dhcp_normal_abnormal_sets.py" --source-root "E:\organized data dhcp" --out-root "E:\organized_data_dhcp_split"
```

## Validate Uploaded Server Data

After uploading the organized `data/` folder to a server, run:

```bash
python code/data-organise/validate_uploaded_data.py --data-root /path/to/data --out-dir reports/upload_validation
```

It checks all three datasets:

```text
BONBID_HIE/
dHCP/
FeTA/
```

Expected layout:

```text
data/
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
```

Outputs:

```text
reports/upload_validation/uploaded_data_summary.csv
reports/upload_validation/uploaded_data_issues.csv
reports/upload_validation/uploaded_data_inventory.csv
reports/upload_validation/uploaded_data_report.md
```

Exit codes:

```text
0 = complete
1 = warning, for example non-portable metadata paths or unusually small files
2 = error, for example missing metadata/image/mask files
```

Optional full-file hash check:

```bash
python code/data-organise/validate_uploaded_data.py --data-root /path/to/data --out-dir reports/upload_validation --hash
```
