# M1_graph

ONNX checker 检查图，绑定符号 L 后推断张量并按节点名划分阶段，写入 graph.json、nodes.csv 和未解析名称列表。示例应有 5 个节点。自定义算子缺少类型推断时保留未知尺寸。阶段文件为阶段到节点名数组的 JSON/YAML 映射。

在项目根目录执行 `python -m M1_graph.run --demo --out outputs/demo/M1`，生成 result.json 和 report.json。实际数据用 `--input path/graph.onnx --stages config.json` 替换 `--demo`，用 --length 指定 L。

## 两种 ONNX 输入路径

- 动态图使用 `python -m M1_graph.run --demo --graph-mode dynamic --length 32 --out outputs/m1-dynamic`。先把用户指定的符号绑定到输入、已有中间描述及输出，再执行 ONNX 严格形状推断。不会向原文件写回，也不会读取另一条路径来填空。
- 静态图使用 `python -m M1_graph.run --demo --graph-mode static --length 32 --out outputs/m1-static`。实际输入可用 `--input 'data/raw/model_{L}.onnx'`。校验物理维度，文件不存在或长度不符时不替换为邻近长度。
- 对实际图用 `--length-axis tokens 1` 指定输入名与从零开始的轴。默认动态绑定符号 L，单输入静态图默认第 0 轴。多输入图和非首轴长度请明确指定。auto 只用于单图检查。
- `shape_stats` 以非图输出的节点输出张量为分母。exported_complete 为推断前维度全部具体的数量，recovered 为绑定和推断补齐的数量，missing 列出仍不完整的名称。未导出与含符号的形状都计入推断前不完整。缺失维度不能当作 0。

参考 [项目使用说明](../README.md) 中的双路径对照。额外示例 `examples/shape_gap.py` 通过 Add 计算 Reshape 的目标参数，演示真实存在未解析中间维度的情况。它没有时延标签，仅用于结构比较。
