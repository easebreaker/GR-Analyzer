# M3_mapping

输入 GraphInfo 和 ProfileRun。按关联 ID、签名、形状及上下文确认，返回 records、rules、specs、覆盖及未解析节点。仅支持示例算子和可选尾部 Cast，假设同流记录按执行顺序排列。缺失来源证据时不确认。示例应有 5 条记录，6 个任务，时间覆盖率 1。

在项目根目录执行 `python -m M3_mapping.run --demo --out outputs/demo/M3`，生成 result.json 和 report.json。实际数据用 `--input path/graph.json --profile config.json` 替换 `--demo`，其中 config.json 是 ProfileRun 文件。
