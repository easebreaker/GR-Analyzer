# M1_graph

ONNX checker 检查图，绑定符号 L 后推断张量并按节点名划分阶段，写入 graph.json、nodes.csv 和未解析名称列表。示例应有 5 个节点。自定义算子缺少类型推断时保留未知尺寸。阶段文件为阶段到节点名数组的 JSON/YAML 映射。

在项目根目录执行 `python -m M1_graph.run --demo --out outputs/demo/M1`，生成 result.json 和 report.json。实际数据用 `--input path/graph.onnx --stages config.json` 替换 `--demo`，用 --length 指定 L。
