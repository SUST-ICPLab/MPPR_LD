# Evidence path mapping / 证据路径映射

[完整映射 CSV](../release_metadata/EVIDENCE_PATH_MAP.csv)逐文件记录原项目路径、包内路径、类型和本版文件 SHA256。

| 原项目文件类型 | 包内实际位置 |
|---|---|
| 选入的 `code/<relative>` 聚合证据 | `evidence/aggregate/original_tree/<relative>` |
| 选入的 `code/<relative>` 历史记录 | `docs/research_records/original_tree/<relative>` |
| 源码与运行入口 | 继续位于 `code/<relative>` |

以 CSV 的实际行和 release_path 为准，并非每个原项目文件都已公开。一个原文件可以同时映射为历史记录和聚合证据。没有映射的文件可能是未收入快照的历史输出或受控资产，不应据此推断源项目文件已丢失。

冻结 gate、协议与结果 JSON 内的原始路径和哈希未改写。CSV 中 release_sha256 是当前公开文本的校验值；2026-08-04 打包时做过机器路径脱敏，个别文件的公开字节可能不同于历史原文件。不要用新版哈希覆盖历史 provenance。

CSV 只提供导航，不会创建原路径文件或自动恢复运行环境。要运行依赖原目录的审计，需要在独立受控工作目录恢复对应文件，并按历史身份核验；不要将病例表、影像和权重复制到公开包。

本版只新增一张经列名与五组内容核对的 Step18 聚合表：paper_primary_table.csv，不含逐病例、逐 seed 明细或个体标识。