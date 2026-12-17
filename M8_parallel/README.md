## M8 渐进规划

运行 `python -m M8_parallel.run --demo --out outputs/demo/M8`，使用共享 ONNX 和 examples/demo.json 中两台合成设备的确定性时延函数。首个设备在 1–40、41–70、71–90、91–100 分别选择 1、2、4、8 卡。result.json 提供逐点查询、分段、候选图路径和 M7 扫描，report.json 记录分段数与异常。区间仅对给定长度网格成立。单独使用 `--input path.json` 时给出 graph（含 graph_path）、hardware_candidates（含 device_id 的对象数组）、lengths、slo_us、synthetic 及 predictions（设备名-策略-卡数，如 cpu_sim-serial-1、cpu_sim-tp-2、cpu_sim-cp-2，再按长度字符串索引 M6 预测）。实际在线推断走根目录 plan.py。

按设备递增卡数，仅对未解决点比较相同卡数下的 safe 时延。allow_estimates 可允许未校准候选用于分析，不能据此认证部署。只支持整个 FP16 双 MatMul 门控小图（动态 L 或逐长度静态文件）。TP 切中间通道后外部求和，bytes_per_token 乘全局长度得到每 rank 的消息大小，非总链路流量。CP 仅在 token 独立且整除时使用，假定输入和输出均已分片。NumPy 测试以双精度计算验证切分代数，不覆盖 FP16 舍入、HCCL 和硬件执行。
