# Step21 隐私脚本 NPZ v2 修正

首次隐私运行在读取医学 encoder NPZ 的病例 ID 时停止。原因是字符串被保存为 NumPy `object` 数组，
默认 `allow_pickle=False` 会拒绝加载；数值特征没有损坏，也没有产生隐私结果。

v2 入口先在受信任的内部产物上一次性读取 object 字符串，将其转换为不需要 pickle 的 Unicode 数组，
重新打开验证后再执行隐私筛查。转换不改变任何数值 embedding，并输出输入/输出 SHA256 receipt。

```bash
SUBSAMPLE_REPEATS=2000 \
bash code/ultra/21_top_journal_validation/run_privacy_internal_val_v2.sh
```

有效隐私结果目录是 `evaluation/step21_privacy_internal_val_v2/`。旧目录若存在不完整文件，不得报告。
