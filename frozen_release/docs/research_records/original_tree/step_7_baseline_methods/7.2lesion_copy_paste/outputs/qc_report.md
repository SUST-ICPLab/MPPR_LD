# 病灶 Copy-Paste QC 报告

本报告用于检查 copy-paste 合成病灶样本是否适合作为 baseline 数据。

## QC 阈值

- pasted_volume_ratio: 0.5 to 1.75
- image_std_ratio: 0.35 to 3.0
- max_original_lesion_overlap: 0.0
- finite_ratio >= 1.0

## 汇总

- total_synthetic_samples: 78
- qc_pass: 64
- qc_fail: 14
- used_heatmap_samples: 64

## 问题计数

- exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。: 14

## 失败样本

- synthetic=014_cp0002 target=014 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=072_cp0010 target=072 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=234_cp0024 target=234 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=272_cp0028 target=272 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=303_cp0033 target=303 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=309_cp0036 target=309 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=355_cp0046 target=355 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=379_cp0055 target=379 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=405_cp0058 target=405 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=439_cp0064 target=439 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=445_cp0068 target=445 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=446_cp0069 target=446 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=455_cp0076 target=455 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
- synthetic=456_cp0077 target=456 donor= component= issues=exception:尝试 200 次后仍未找到不重叠的粘贴位置；最后一次错误=粘贴位置与 target 原始病灶重叠。 volume_ratio=NA
