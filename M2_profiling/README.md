# M2_profiling

读取 JSON ProfileRun 或 CSV 事件表，规范为微秒并去重。示例有 6 个实例，共 26 us。格式配置支持 unit（ns/us/ms/s）和 aliases（标准键到原始列名），shape 为 JSON 数组。仅汇总记录不能映射。不同 rank 时间不对齐，所有实例总和仅表示工作量。

在项目根目录执行 `python -m M2_profiling.run --demo --out outputs/demo/M2`，生成 result.json 和 report.json。实际数据用 `--input path/profile.json --format config.json` 替换 `--demo`，另可用 --context 指定上下文文件。
