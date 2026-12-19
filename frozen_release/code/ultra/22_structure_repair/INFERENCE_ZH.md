# 第十九轮修复模型推理

第十九轮已经通过两个训练种子的12tune、12audit完整工程验收及真实推理一致性核验。主种子在审计前固定为20260920；原Step16C与AE权重继续保留，修复作为独立适配层显式加载。

在服务器项目的`code/ultra/22_structure_repair/scripts`可导入：

```python
from load_verified_structure_repair import load_verified_decoder

decoder, norm = load_verified_decoder(acceptance_path)
image, checks = decoder.decode_multiscale(
    low, residual,
    norm["channel_mean"], norm["channel_std"],
    source_support, protected_lesion,
    purpose="generated",
)
```

`acceptance_path`指私人实验根目录下`repair19/ENGINEERING_ACCEPTANCE.json`。服务器本次私人根为`<PROJECT_ROOT>/Step22_Private_Debug_20260920`。加载器核对固定AE、修复权重和验收证据哈希，需保留该私人证据目录。运行环境使用服务器既有`infants`环境和CUDA；已验证float32执行路径。

输入要求：

- `low`是原归一化低频latent，float32，形状`(1,2,16,16,16)`；`residual`形状`(1,2,64,64,64)`，二者必须在同一设备。不要提前反归一化，函数使用验收绑定的parent归一化参数。
- `source_support`与`protected_lesion`均为共同128³工作网格上的二值数组。支持必须是生成条件原来的全分辨率来源，不能随意替换为重采样或新阈值轮廓。
- `purpose="paired"`只用于配对重建；所有生成输入（有病灶、无病灶及各变体）均使用`purpose="generated"`。同来源有/无病灶变体使用相同保护病灶mask，与验收合同一致；不是按病例编号或数据划分路由。
- 返回CUDA图像形状`(1,1,128,128,128)`、值域[-1,1]，以及原输入latent的Q/低频保持数值。函数执行保护区不变与累计修正上限检查；保存影像应使用既有工作网格空间信息，所有影像和权重留在私人目录。

本入口不使用来源MRI强度或评估轮廓。真实20输入集成和经此加载入口的5输入检查均与原评估输出逐值一致。它修复了约定的工程指标；边界带局部变异减少、两个变体的有限多样性证据、历史预训练病例及缺乏专家组织标注/外部验证的局限仍在。

完整结果见[逐项验收](../../../docs/server_debug_20260920/REPAIR19_COMPLETION_AUDIT.json)及[实验记录](../../../docs/server_debug_20260920/REPAIR_EXPERIMENTS_ZH.md)。
