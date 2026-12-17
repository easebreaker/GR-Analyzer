# GR Analyzer V0.1

内网验证请从 [GR 模型与 910C Profiling 验证任务书](INTRANET_VALIDATION.md) 开始，按步骤复现 Demo、接入实测数据并核对留出结果。

本地 CPU 演示，从 ONNX 与逐实例 Profiling 建立性能知识库，再对新图、未测长度和并行候选做时延分析。仓库仅含合成数据。结果见 [实验报告](EXPERIMENT.md)，原始要求见 [实施任务书](GR_Analyzer_Codex_Implementation_Plan.md)。

## 算子注册表

[M2–M6 共享注册表](operator_registry/README.md)支持离线查询、候选审核和按实例及时延统计覆盖率。安装依赖后运行 `python -m operator_registry.run --demo --out outputs/demo/registry`，查看 [11 个算子的示例报告](operator_registry/examples/report.md)。

## 运行

在项目根目录执行。当前工作区已有 .venv，可直接从激活开始。新环境按实测 Python 3.9.6、macOS arm64 锁定。其他平台请参考 pyproject.toml 的直接依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pytest -q
python train.py --demo --out outputs/integration/train
python predict.py --demo --knowledge outputs/integration/train/knowledge --out outputs/integration/predict
python plan.py --demo --knowledge outputs/integration/train/knowledge --out outputs/integration/plan
```

执行 `sh verify.sh` 可一次跑完测试、全部独立示例、三个入口和留出图预测。样例已生成，无需运行生成器。需要从种子 42 重建时运行 `python generate.py`，它会更新 data/fixtures 下的合成文件。不要把实测数据放入此目录。每次独立实验使用不同的 --out 目录，复用目录会更新同名文件。每份 result.json 和 report.json 均含运行 ID 和协议版本。

```bash
K=outputs/integration/train/knowledge
python predict.py --demo --length 16 --mode direct --knowledge "$K" --reference data/fixtures/profile.json --out outputs/direct
python predict.py --demo --mode auto --length 320 --knowledge "$K" --out outputs/extrapolated
python predict.py --demo --onnx data/fixtures/held_out.onnx --knowledge "$K" --out outputs/new
python plan.py --demo --knowledge "$K" --slo-us 55 --out outputs/slo55
```

## 静态与动态 ONNX 对照

```bash
python compare_onnx.py --demo --out outputs/onnx-comparison
python -m M1_graph.examples.shape_gap --out outputs/gap-input
python compare_onnx.py --config outputs/gap-input/config.json --shapes-only --out outputs/gap-comparison
```

第一条命令让两条路径共享同一批 Profiling 和长度拆分，各自训练、校准并在相同留出集评估。第二组仅比较图，不需要实测数据。查看 report.md 汇总、comparison.csv 每个长度的形状完整率、映射和预测，以及 result.json 中按节点 ID 对齐的差异。解析时间包含读取和推断，受缓存影响，不能当作设备执行时延。文件大小不含外部权重。

```yaml
graph_mode: dynamic
onnx: data/raw/model_dynamic.onnx
static_onnx: "data/raw/model_{L}.onnx"
length_axis: {input: tokens, axis: 1}
```

将上面字段按实际模型写入配置。静态图也可用长度到文件名的映射，如 `static_onnx: {16: data/raw/a.onnx, 32: data/raw/b.onnx}`。动态路径优先用于同一张图可正确补齐中间形状的情况。静态路径用于按长度导出的图，需准备对应文件。两者均可单独运行，CLI 用 `--graph-mode` 选择。比较入口会自动运行两者。

```bash
python train.py --demo --graph-mode static --out outputs/static-train
python predict.py --demo --graph-mode static --knowledge outputs/static-train/knowledge --length 40 --out outputs/static-predict
python plan.py --demo --graph-mode static --knowledge outputs/static-train/knowledge --out outputs/static-plan
```

知识库按图模式隔离。静态图按 L 保存文件哈希，未登记的静态文件可估计，但标为待验证。动态新长度可复用同一图的校准，仍需满足环境、形状、映射和适用域检查。单图训练或预测不能跨路径复用知识库。静态规划按长度分别生成局部图，候选文件位于 `candidates[候选ID].by_length`。两条路径的 TP/CP 仅适用于已支持的示例结构。

## 流程与产物

- [M1 图解析](M1_graph/README.md)、[M2 测定解析](M2_profiling/README.md)、[M3 映射](M3_mapping/README.md)、[M4 特征](M4_features/README.md) 负责 ONNX 校验、形状绑定、事件去重、证据匹配和工作量计算。GraphInfo 只保存解析结果。映射规则仅来自训练长度。
- [M5 训练](M5_training/README.md) 在训练集按 L 分组交叉验证。个体与类别模型分开。knowledge/manifest.json 保存版本、数据类型、运行条件、图和文件 SHA-256。rules.json、performance_models/store.json、hardware.json、fallback.json、tolerance.json 保存规则、数值模型、硬件、系数和容差。curves.csv 可逐样本核查。哈希用于核对一致性，请只使用可信本地知识库。
- [M6 预测](M6_prediction/README.md) 的独立示例自行构造模型。根入口 predict.py 只读知识库、配置和 ONNX，提供 --reference 时才读取参照值。kernel 默认先展开底层任务，缺规则整节点回退。direct 直接使用 OP。auto 结合兜底等级和交叉验证误差选择。L1 为个体拟合，L2 为类别修正，L3 为可用参考最大值乘系数或经验值。coverage 指 L1 节点比例。safe 是加容差后的估计，不保证上界。
- [M7 边界](M7_boundary/README.md) 和 [M8 并行](M8_parallel/README.md) 扫描指定长度网格。plan 输出 result.json、strategies.csv、traces.json 和 ranks/ 下的局部图。逐长度先最少设备，再比较同一设备数的 safe 时延。局部图重新解析、应用规则和预测。每个阶段取最慢 rank，再计一次开销。TP 使用环形 AllReduce 近似，通信时间为 2(p−1)/p × 每 rank 消息字节 / bytes_per_us。CP 假设输入输出已经按 token 分片。若不允许未校准的分析候选，请将 hardware.yaml 中 allow_estimates 设为 false。
- [M9 评估](M9_evaluation/README.md) 校验 ID 与上下文，输出 report.md、metrics.csv 与 JSON。比例指标范围通常为 0 到 1，MAPE 可超过 1。低估与覆盖比较容许 1e-9 us 的浮点误差。无真值不报精度。

## 内网接入

在内网复制 configs/demo.yaml，设 synthetic 为 false，更换 onnx、stages、hardware、fallback、split、context 与 profiles。相对路径以当前工作目录为准。实测文件放在忽略的 data/raw/，不需要外部服务。使用新的输出目录分开保存合成与实测知识库。

```bash
python train.py --config data/raw/run.yaml --out outputs/real01/train
python predict.py --config data/raw/run.yaml --knowledge outputs/real01/train/knowledge --onnx data/raw/new.onnx --out outputs/real01/predict
python plan.py --config data/raw/run.yaml --knowledge outputs/real01/train/knowledge --out outputs/real01/plan
```

1. 提供相同模型版本的 ONNX 和 PyTorch Eager + CANN 测定，确认导出、融合、动态轴 L 和节点来源。stages 按节点名分组。每个 ProfileRun 一个 JSON，profiles 可为 glob 或路径列表，亦可由 --profiles 指定。CSV 可用配置列表中含 path 和 context 的对象。format.unit 决定时间单位，format.aliases 从标准键映射到原始事件列名。见 [样例](data/fixtures/profile.json) 和 [字段](common/schemas.py)。
2. 每次测定提供唯一 run_id、model_id、graph_id（ONNX graph.name）、device_id、execution_mode、software_version、parallel_degree、strategy、dtype、input_spec.L。预测配置 context 指定同一环境和固定 dtype，另给出独立估计的 gap_us、boundary_us、sync_us、communication_us。缺省开销按零计，未测项应在外部记录并补测。不能把测试 E2E 反推成预测开销。多流或重叠执行在配置声明 multi_stream 或 overlap。
3. kernel_events 提供 event_id、kernel_type、shape（输入后接输出）、dtype、duration_us、start_us、end_us、rank、stream、core_type、correlation_id。可选 op_events、stage_events、e2e_us。缺失值用 null 并记录原因。缺标签跳过，缺事件关联时 M3 在单 Rank 单流内尝试唯一匹配，推断结果单独标记并要求验证，缺形状保留缺失特征。仅 count/total_time 的汇总表无法建立实例映射。不同 rank 不直接比较时间戳。重复长度必须属于同一分组。
4. 仅在已经确认串行或具有相应执行合同的路径解释汇总时延。真实接入先检查少量长度的映射和分阶段时延，再补测边界附近与 TP/CP。没有实测校准、显存和部署证据时不能据此部署。当前未验证任何 msprof 版本、910C 或 910B3。

## 复用与范围

直接调用 ONNX、NumPy、scikit-learn、PyYAML、pytest 和 Python 标准库。pandas 与 joblib 随环境锁定，表格写入使用标准库 csv，模型采用 JSON 数值参数，不加载 pickle。没有复制或改编第三方源码，无需记录源码 commit。按任务书参考 Vidur 的特征回归思路。当前环境没有 GenZ，M4 自行计算逻辑 Bytes 与 FLOPs，M5 保留物理模型协议。未接入 GenZ、CANNBot、torch_npu 或真实 NPU。未实现 OM、通用 N:M、任意模型自动并行或可直接部署的分布式程序。
