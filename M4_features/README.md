# M4_features

输入 GraphInfo 和 ProfileRun，输出 OP 与 kernel 特征表。矩阵乘按输出元素数乘两倍 K 计算，逐元素按单次操作估计（含 Sigmoid），逻辑字节统计输入输出，View/Reshape 假定零搬运。无 GenZ 依赖，逻辑量不能替代 HBM 测量。示例 n0 为 1024 FLOPs 和 448 字节。

在项目根目录执行 `python -m M4_features.run --demo --out outputs/demo/M4`，生成 result.json 和 report.json。实际数据用 `--input path/graph.json --profile config.json` 替换 `--demo`，其中 config.json 是 ProfileRun 文件。
