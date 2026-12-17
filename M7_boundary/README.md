## M7 离散 SLO 边界

`python -m M7_boundary.run --demo --out outputs/demo/M7` 使用 examples/demo.json 和合成函数 10+L us、10% 容差，在 55 us 下名义上限 45、安全上限 40。改用 `--input path.json` 传入含 slo_us、predictions（键为十进制长度字符串、值为 M6 GraphPrediction）、可选 policy、synthetic 的对象。

result.json 和 report.json 记录逐点状态、连续前缀、各段及末个满足点。区间只覆盖所给离散网格，无插值。只有结构有效、域内、校准且验证状态合适的点计入边界。未证明显存或部署可行，结果最多表示时延可行。提供 stages 时按最后一点时延加最近一步正增长排序，不能推导并行收益。
