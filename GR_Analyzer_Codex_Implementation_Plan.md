# GR-Analyzer：Codex 多子代理实现任务书

版本：V0.1 / 设计与实施规范（不是已实现代码）

## 0. 给主 Agent 的执行指令

在当前本地仓库实现可独立验证的 GR 性能预测与渐进式并行规划 Demo。先检查仓库已有代码、依赖、数据格式及可用的 Codex 子代理能力；不覆盖用户已有改动。优先复用已有函数和成熟库，不能确认的接口先做最小调用验证。若当前 Codex 环境支持子代理，按 M1–M9 分派；否则按同一任务边界使用独立工作树或分批执行。不要假定特定的子代理 API 存在。主 Agent 负责接口、fixture、依赖版本、集成及最终报告，不把集成责任交给单个子代理。

目标：本地 CPU 环境先通过合成数据完成离线训练、新图预测、未知算子数值兜底、容差、SLO 长度边界、最小设备数规划。真实 GR/910C 数据仅通过内网适配器导入，不上传外网。合成数据和真实实验必须分开标注。不要将合成实验当成 NPU 精度或部署能力验证。

约束：ONNX 是唯一主计算图；PyTorch Eager + CANN 为当前性能数据执行环境；暂不处理 OM。优先支持经过证据确认的 ONNX 高层 OP → Kernel 1:1 / 1:N；ONNX 导出可能分解算子，Eager 也可能有融合/复合算子，例外保留并兜底，不强行匹配。保持高层直接拟合基线与 Kernel 汇总路径，默认先用 kernel 路径验证，direct 用于对照及缺映射时兜底。禁止引入新的 PU/IR。阶段划分可手工配置。并行模板仅支持实际需要的子图；第一版不要求生成可直接部署的分布式 OM/PyTorch 程序。分析合法性和实际部署验证分开。

## 1. 复用与依赖

- ONNX：`onnx.load`, `onnx.checker`, `onnx.shape_inference`，必要时用符号尺寸绑定或对 fixture 做 shape specialization；不自行重写 ONNX 解析器。
- NumPy / pandas / scikit-learn / joblib / pytest / PyYAML：数据处理、回归、模型持久化、配置、测试。Vidur 的公开实现作为回归、特征、缓存和模型选择参考（https://github.com/microsoft/vidur/tree/main/vidur/execution_time_predictor）；优先直接调用 sklearn，不为了复用而引入 LLM scheduler。若复用实际源码，记录 commit、路径、许可证及改动。
- GenZ（https://github.com/astra-sim/GenZ-LLM-Analyzer）：优先检查可独立调用的 workload/operator/system 函数，能复用就使用；否则实现最小 FLOPs/逻辑 Bytes 计算并注明是参考公式，不声称已接入 GenZ。物理模型接口保留，非 V0.1 强依赖。
- CANNBot / msprof / torch_npu：真实采集与格式适配的参考；本地不要求 NPU、CUDA、CANN 或下载真实模型。输入格式未经验证时，不宣称支持所有版本。
- 所有新增依赖由主 Agent 集中维护 pyproject.toml；固定可运行版本，记录实际环境。不得把未验证的第三方代码或未知 pickle/joblib 模型当作可信输入。

## 2. 仓库结构和所有权

```text
GR-Analyzer/
  pyproject.toml                 # 主 Agent
  README.md                      # 主 Agent
  common/                        # 主 Agent；合同冻结后禁止子 Agent 擅改
    schemas.py                   # dataclass / JSON schema；schema_version
    io.py                        # JSON/CSV IO、校验、原子写入
    interfaces.py                # 公共 Protocol / 类型
    errors.py
  configs/                       # 主 Agent
    demo.yaml
    hardware.yaml
    stages.yaml
    fallback.yaml
  data/
    fixtures/                    # 主 Agent；共享、只读、合成数据
    raw/                         # 用户本地真实数据，gitignore
    processed/                   # 运行生成，gitignore
  M1_graph/
  M2_profiling/
  M3_mapping/
  M4_features/
  M5_training/
  M6_prediction/
    fallback/
    tolerance/
  M7_boundary/
  M8_parallel/
    templates/
  M9_evaluation/
  knowledge/                     # 运行生成：按训练 run 隔离
    mapping_rules/
    performance_models/
    hardware/
    fallback/
    tolerance/
  outputs/                       # 运行生成：run_id / module_id 隔离
  train.py                       # 主 Agent
  predict.py                     # 主 Agent
  plan.py                        # 主 Agent
  tests/integration/             # 主 Agent
```

每个 M* 目录必须包含 `__init__.py`、`run.py`、`README.md`、`tests/`、`examples/`、实现文件。统一入口 `python -m Mx_name.run --demo --out outputs/demo/Mx`；另外提供实际输入文件参数。每个示例独立可运行，不要求先运行前序模块；使用只读 fixture 或本模块 examples 下的独立小样本。所有 CLI 输出至少包含 result.json（或表格+manifest.json）和 report.json；README 解释输入、处理过程、输出、运行命令、限制。每个报告注明 synthetic/real、输入来源、版本、失败/异常、指标、运行时间；不把 mock 输出冒充真实实现。

## 3. 并行开发管理

### Gate 0：主 Agent 先完成公共合同

1. 检查现有仓库，冻结目录、schema_version、函数签名、时间单位、ID、数据缺失与异常规则。
2. 创建统一合成 fixture 与独立期望结果（见第 4 节），固定随机种子；先写合同测试。
3. 为每个 Agent 指定独占目录；共享文件只允许主 Agent 修改。若支持 Git worktree，分别在独立分支/工作树开发；不支持时确保文件所有权不重叠。
4. 每个 Agent 收到本任务书、公共接口、fixture、自己模块的任务和验收标准。发现合同不足，向主 Agent 提交接口变更请求，不擅改共享代码。

### Gate 1：并行实现

M1–M9 可同时启动。M3 使用 M1/M2 fixture，M4 使用预定义 graph/event/mapping fixture，M5 使用 feature fixture，M6 使用模型 stub 与可独立生成的合成模型，M7 使用确定性 predictor stub，M8 使用 ONNX 小图及 planner stub，M9 使用明确的预测/真实记录。上游 fixture 是真实合同的样例，不是上游实现。子 Agent 不等待其他 Agent，也不修改其他模块。

### Gate 2：主 Agent 联调

合并顺序：common → M1/M2 → M3/M4 → M5 → M6 → M7/M8 → M9。逐级替换 stub 为实际模块；集成测试失败先定位责任模块，不能靠改 fixture 让测试通过。若接口调整，主 Agent 更新合同和所有受影响测试。记录每个模块测试结果、命令、失败原因及未实现功能。

### Gate 3：真实数据适配（后续）

在内网用一个 GR 模型与 910C、固定 dtype/执行模式、少量长度验证 ONNX/PyTorch 来源、1:1/1:N、阶段归属、时延误差；再扩展已测 TP/CP。只有真实实验可判断实际精度。对 910B3 无测定数据时只能给未校准数值，不称已支持部署。

## 4. 公共数据协议及合成示例

全部内部时间单位为 us，显示 ms 时除以 1000；Shape 为整数列表或符号；dtype 统一如 float16；所有测定均携带 `run_id`, `model_id`, `graph_id`, `device_id`, `execution_mode`, `software_version`, `parallel_degree`, `strategy`, `input_spec`。未知字段用 null 并保留 reason，不编造。ID 必须唯一且稳定；Kernel 实例 ID 不等于 Kernel 类型；跨 Rank 时间戳不直接比较。

### 4.1 统一小图

构造动态 L 的 ONNX 小图：X[L,4] → MatMul W[4,8]（n0）→ Add Bias[8]（n1）→ Sigmoid（n2）→ Mul（n3，乘以 Add 的结果）→ MatMul W2[8,4]（n4）→ Y[L,4]。阶段 A = n0,n1；阶段 B = n2,n3,n4。该图只是演示计算链路，不声称是 GR Attention。固定 L=16 时，n0 FLOPs=1024，n0 理想逻辑 Bytes=448（FP16；16×4+4×8+16×8 个元素）。n1/n2/n3 的输出均 [16,8]，n4 输出 [16,4]。

基础映射 fixture（人为设定，不代表真实 CANN）：n0→MatMulV3，n1→Add，n2→Sigmoid，n3→Mul，n4→MatMulV3 + Cast（示例 1:N；两任务 shape 由 fixture 明确定义，假设实现内部临时转换且输出仍为 FP16）。额外创建一个未知 custom-domain 节点或在记录中屏蔽 n4 映射，用于兜底测试；不得破坏标准图 checker 的主用例。

单 Rank、串行、L=16 的 Kernel 时延 fixture：n0=10，n1=2，n2=3，n3=2，n4 的 MatMul=8、Cast=1，单位 us。Stage A=12，Stage B=14，Kernel 合计=26；另有独立 Gap=2，边界开销=1，E2E=29。真实测定不能假定这种加法，需根据执行依赖与独立开销验证。

训练样本长度建议 [8,16,24,32,48,64,96,128,160,192,224,256]，按长度分组划分训练/校准/测试（例如训练 8,16,32,48,64,96,160,256；校准 24,128；测试 192,224），每组重复若干次，使用确定性函数生成数据、保存生成器和真实函数说明。小样本校准仅演示，不证明生产覆盖率；另建留出算子/模型/外推 fixture。合成 timing 可按 L/16 比例增长，选择固定开销及噪声时确保上面的 L=16 无噪声单测独立存在。不要为使拟合测试通过而事后更改真实标签。

### 4.2 合同表（主 Agent 实现并冻结）

| 产物 | 最小字段 | 生产者 → 消费者 |
|---|---|---|
| GraphInfo | graph_id, nodes[{node_id,op_type,domain,attrs,inputs,outputs,input_shapes,output_shapes,dtypes,stage_id,source_ids}], tensor metadata, input_spec, unresolved_shapes, graph_path | M1 → M3/M4/M6/M8 |
| ProfileRun | context, kernel_events[{event_id,kernel_type,shape,dtype,duration_us,start_us,end_us,rank,stream,core_type,correlation_id}], op_events 可选, stage_events 可选, e2e_us 可选, gap/boundary 可选 | M2 → M3/M4/M5/M9 |
| MappingRecord | graph_id,node_id,event_ids,match_status,evidence,confidence,context | M3 build → M4/M5/M9 |
| MappingRule | rule_id, source_signature, target_kernel_specs, shape_rules, context_constraints, validated_domain, provenance, status | M3 build → M3 apply |
| KernelSpec | owner_node_id, spec_id,kernel_type,shapes,dtype,dependencies,rank,rule_id,status | M3 apply → M4/M6 |
| FeatureRecord | object_id,granularity,signature,category,features,feature_units,context,label_us 可选,missing_features | M4 → M5/M6 |
| ModelManifest | model_id,granularity,signature/category,feature_order,model_type,artifact_path,domain,context,metrics,split_id,version | M5 → M6 |
| PredictionResult | object_id,granularity,latency_us,tolerance_us,safe_latency_us,model_source,fallback_level,domain_status,calibration_status,assumptions,warnings | M6 → M7/M9 |
| GraphPrediction | node/stage/kernel results, e2e_us,safe_e2e_us,coverage,fallback_counts,structural_status,validation_status,memory 可选 | M6 → M7/M8/M9 |
| StrategyCandidate | device_id,p,strategy,rank_graph_paths,layout,communication,structural_status,deployability_status | M8 → M1/M6/M7 |
| BoundaryResult | candidate_id,valid_intervals,continuous_prefix_max,nominal_max,safe_max,reason,feasibility_status | M7 → M8/M9 |

允许公共接口传递 Python dataclass，同时落盘 JSON/CSV 用于复现；嵌套字段用 JSON 或 CSV 内 JSON 字符串明确编码。保留原始 ONNX，GraphInfo 仅为解析结果而非新 IR。所有结果带 schema_version 和 run_id；模型/规则通过签名和上下文匹配，不按名称盲目复用。

## 5. 子 Agent 任务卡（每个模块独立运行）

### M1：ONNX 图解析

文件：parser.py / shape_inference.py / stage_partition.py / run.py / tests/ / examples/。
接口：`parse_graph(onnx_path, input_spec, stage_config) -> GraphInfo`。
任务：ONNX checker、读节点/张量/initializer、依赖、静态/符号 Shape 绑定、来源元数据（若存在）、配置化阶段归属。无法推导则报告，不随意填维度；跳过权重实际分配以控制资源。
示例：对统一小图绑定 L=16，输出 n0 输入 [16,4],[4,8]、输出 [16,8]；再绑定 L=32，检查依赖不变、Shape 更新。输出 graph.json、节点表、未知维度报告。
验收：五节点、阶段归属及依赖与 fixture 一致；包括动态维度缺失、重复节点名、非法图、未支持自定义 OP 的负例。命令：`python -m M1_graph.run --demo --out outputs/demo/M1`。

### M2：Profiling 解析

文件：parser.py / normalizer.py / run.py / tests/ / examples/。
接口：`parse_profile(path, context, format_config) -> ProfileRun`。
任务：适配 fixture CSV/JSON；真实 msprof 字段由可配置别名/版本适配器处理；保留实例、rank、stream、shape、duration、关联证据、阶段与 E2E（如有）。只解析，不做高低层匹配。
示例：导入 6 条 kernel event，时延合计 26 us、Gap=2、boundary=1、E2E=29；报告字段缺失和统计一致性。增加只有 count/total_time 的负例：可聚合展示，但标记 instance_mapping_unavailable。
验收：单位转换正确、不重复计数、不同 rank ID 不冲突、跨 rank 时钟不比较、缺失数据不编造。命令：`python -m M2_profiling.run --demo --out outputs/demo/M2`。

### M3：简单映射

文件：matcher.py / rule_builder.py / rule_applier.py / coverage.py / run.py / tests/ / examples/。
接口：`build_rules(graph, profile) -> (records, rules)`；`apply_rules(graph, rule_store, context) -> (kernel_specs, unresolved_nodes)`。
任务：先来源/关联 ID，再语义、Shape、顺序和上下文；后几项不足以唯一确认时标记 ambiguous。1:1/1:N 规则记录条件、Shape 转换、底层任务数和依赖。Shape rule 只允许预定义函数/安全表达，不 eval 任意字符串。训练与新图分别使用 build/apply。
示例：n0→1 个 Kernel，n4→2 个 Kernel；五个高层节点对应六个 Kernel。应用到 L=32 时推导新 Shape；屏蔽 n4 规则时保留 unresolved n4，禁止造出伪 Kernel。输出 records/rules/specs 和覆盖率。
验收：合成真值匹配 100%，未知与歧义负例不误匹配；规则适用环境不符时拒绝确认映射；统计节点覆盖率和已归属 Kernel 时间覆盖率。命令：`python -m M3_mapping.run --demo --out outputs/demo/M3`。

### M4：工作量特征

文件：matrix.py / elementwise.py / data_movement.py / indexing.py / communication.py / extractor.py / run.py / tests/ / examples/。
接口：`extract_op_features(graph) -> list[FeatureRecord]`；`extract_kernel_features(events_or_specs, context) -> list[FeatureRecord]`。
任务：统一训练/预测特征定义；按类别处理 FLOPs、逻辑 Bytes、Numel、索引量、消息量、通信组等；真实 HBM bytes 单独字段。支持 batched matmul 的正确 batch 维；reshape/view 不默认有搬运；不把非算术 op 硬算 FLOPs。
示例：n0 在 L=16 的 FLOPs=1024、逻辑 Bytes=448；L=32 的 FLOPs=2048、逻辑 Bytes=832。另用 Gather 和 AllReduce 小样例测试索引量与消息量；未知特征返回 missing_features。
验收：手算一致，训练/预测相同 Shape 得到相同 feature 向量；维度不兼容报错。命令：`python -m M4_features.run --demo --out outputs/demo/M4`。

### M5：训练、类别模型与校准

文件：dataset.py / trainer.py / empirical.py / analytical.py / model_selection.py / category_training.py / fallback_calibration.py / tolerance_calibration.py / run.py / tests/ / examples/。
接口：`train_models(features, split_config, model_config) -> ModelStore`；`calibrate_fallback(...) -> FallbackStore`；`calibrate_tolerance(...) -> ToleranceStore`。
任务：使用 sklearn 线性、多项式、随机森林；按长度/Shape/配置分组切分，训练内 CV 选模型；校准集单独拟合兜底/容差；最终测试集不参与选模。直接 OP/Stage 模型与 Kernel 模型分开，类别共享模型 + 个体修正（小样本可选择直接个体模型）；类别模型训练应区分可兼容工作量与粒度。保存模型与 feature_order、适用域、指标、版本。GenZ 物理模型暂可只提供可插拔接口；若接入，校准有效算力/带宽而非硬套峰值。
示例：使用合成多长度 feature 表训练 MatMulV3、阶段 A、类别 Matrix 模型；留出特定实现测试类别兜底；输出预测曲线 CSV、模型、训练/校准/测试指标及容差配置。示例确定性线性真值可用误差 <1e-6 的单测验证回归管线；实际随机森林和真实数据不套该门槛。
验收：重复样本不跨 split、模型加载预测一致、没有 NaN/负时延、样本不足标记未校准；不能把同一测试集当校准集。命令：`python -m M5_training.run --demo --out outputs/demo/M5`。

### M6：预测、汇总、兜底、容差

文件：predictor.py / model_resolver.py / aggregation.py / fallback/{dispatcher.py,high_level.py,category_fallback.py,op_upperlimit.py,extrapolation.py,run.py,tests/} / tolerance/{estimator.py,uncertainty.py,propagation.py,run.py,tests/} / run.py / tests/ / examples/。
接口：`predict_graph(graph, rule_store, model_store, context, mode) -> GraphPrediction`；`resolve_and_predict(object, features, context) -> PredictionResult`；`aggregate(results, execution_contract) -> GraphPrediction`。
任务：direct、kernel、auto 三模式共享 M4；kernel 路径通过 M3 展开，按执行合同汇总；direct 路径不要求 M3 成功；auto 根据匹配条件/验证误差选择。同一 OP 或子图只计一次成本，若用高层整体兜底，替换其内部所有 Kernel 成本，不再相加。串行单 Rank 示例可求和；多 Rank 强同步以阶段关键路径与增量通信/同步成本处理，跨流重叠未支持时标记不确定，不把各 Rank 时间相加。Gap/边界/通信不重复计算。
兜底：L1 精确匹配模型或类别+个体修正；映射失败优先可用高层模型；L2 已知类别共享模型×校准系数；L3 op_upperlimit 在相同粒度、同设备、特征可合法转换的参考模型中取最大值×系数；没有可用参考/特征时用配置中正的有限经验默认值，标明假设和未校准，不造 Shape/映射。外推及新设备标记适用域。数值始终返回，但结构不合法或无依据估计不得认证可部署。
容差：以独立校准集的低估残差分位数（相对或绝对，分母设正下限）生成 margin；优先使用整个 E2E 预测路径已校准容差；没有整体校准时用明确的局部容差传播策略与未覆盖开销，不重复叠加同一误差。默认值仅示例/未校准，非严格上界。输出 nominal/safe、fallback level、coverage、calibration/domain status、warnings。
示例 A：固定 stub kernel 时延 10,2,3,2,8,1，汇总 stage A=12、B=14、E2E=29 us；配置 E2E 容差 10% 时 safe=31.9 us（合成政策）。示例 B：移除 n4 映射，使用该 OP 高层模型 9 us，E2E 仍为 29，且不重复计入 MatMul/Cast。示例 C：屏蔽高层及类别模型，使用配置的通用数值，标记 uncalibrated 并保留总时延。fallback 与 tolerance 各自也必须有独立 --demo。
验收：全部节点都有数值或明确错误（非法输入无法计算时拒绝输入，不给伪预测）；合法未知 OP 有有限正估计；safe>=nominal；重复计数/缺映射/外推/非法图/无校准等负例。命令：`python -m M6_prediction.run --demo --out outputs/demo/M6`。

### M7：SLO 边界与瓶颈

文件：bottleneck.py / boundary_search.py / feasibility.py / run.py / tests/ / examples/。
接口：`search_boundary(predict_fn, lengths, slo_us, policy) -> BoundaryResult`；`rank_bottlenecks(graph_prediction) -> list`。
任务：仅在合法、已验证的输入域计算连续安全区间；单调可二分，非单调用离散合法长度扫描/分段；记录名义与保守边界及不连续区间。没有显存或部署证据时状态为 latency_only / validation_required，非完整部署可行。对未知、高风险、未校准结果不得认证。瓶颈排序考虑时延及增长率，不自动假设最大阶段最可并行。
示例：使用确定性 stub nominal=10+L us，safe=1.1×nominal，L 为 1..100，SLO=55 us，则名义上限45、保守上限40。另制造非单调失效点，验证不将后方可行点误当连续安全上界。
验收：边界精确、离散长度合法、无可行/全可行/缺校准/缺显存状态正确。命令：`python -m M7_boundary.run --demo --out outputs/demo/M7`。

### M8：并行图模板与渐进式规划

文件：planner.py / graph_transform.py / templates/tp.py / templates/cp.py / run.py / tests/ / examples/。
接口：`transform(graph, stage_id, strategy, p) -> StrategyCandidate`；`plan(graph, hardware_candidates, lengths, slo, predictor, boundary_search) -> StrategyTable`。
任务：p=1→2→4→8；每种硬件独立，当前较低 p 对某长度可行则不为该长度搜索更大 p；同一 p 对合法 TP/CP 候选比较，尽量减少设备数；对剩余长度继续扩展。TP 优先实现一个可验证的列切分+行切分子图，CP 只实现已经明确语义的模板（例如逐 token 独立子图；不能默认 Attention 本地切分等价）；没有实现时明确 unsupported_template，不伪造可部署图。局部 rank ONNX + 外部 layout/通信描述，不强行假设标准 ONNX 可执行 HCCL。每个变换回 M1/M3/M4/M6/M7；无新数据时标记预测适用范围。
示例 A：对小图的 MatMul W[4,8] 列切分为两个 [4,4]，后续 elementwise 与 bias 相应切分，再将 W2[8,4] 沿输入维切为两个 [4,4]，局部输出 [L,4] 进行 AllReduce sum。用 NumPy 验证重建数值与原图一致（固定 seed, allclose）；每 rank 生成 checker 合法的局部图，通信独立描述。示例 B：planner stub 的单卡/2卡/4卡/8卡安全上限分别 40/70/90/100；输出 1–40、41–70、71–90、91–100，验证单卡可行段不尝试大 p。再加第二硬件 stub，独立输出不同区间。没有真实部署证据时标记 simulated/analysis_only。
验收：资源数、参数切分、局部 Shape、通信消息字节、输出语义、策略优先级正确；非法维度、不可切分节点、8 卡失效、p 增加反而更慢等负例。命令：`python -m M8_parallel.run --demo --out outputs/demo/M8`。

### M9：效果验证与报告

文件：mapping_eval.py / latency_eval.py / fallback_eval.py / tolerance_eval.py / boundary_eval.py / ablation_eval.py / report.py / run.py / tests/ / examples/。
接口：`evaluate(predictions, ground_truth, experiment_config) -> EvaluationReport`。
任务：分层计算映射准确/覆盖率、Kernel/OP/Stage/E2E MAE/MAPE（零值处理）、低估率、兜底占比及误差、容差覆盖率及额外保守开销、SLO 违反率、长度边界误差、设备超额分配。无真值时只输出覆盖/状态，不计算虚假精度。记录耗时和数据范围。支持 direct vs kernel vs kernel+gap/tolerance 的消融，同一留出数据和同一指标比较；报告每个错误可能属于哪个模块，区分诊断假设与已验证原因。
示例：真实 [10,20,30] us、预测 [9,22,27]、safe [11,24,29]，MAE=2 us，MAPE=10%，容差覆盖率=2/3；另对 M7 预测边界40 与真实42 得绝对误差2。输出 report.json、report.md、指标 CSV（图表可选）。
验收：指标与手算相符，缺真值/零时延/错误 ID/不同实验条件不能直接对比；M9 不改变训练模型或预测结果。命令：`python -m M9_evaluation.run --demo --out outputs/demo/M9`。

## 6. 主 Agent 的三条入口

### 离线训练 train.py

`M1 + M2 → M3.build → M4 → M5 → M6(校准/留出预测) → M9`。先按配置/长度分组冻结 split；从训练数据建立映射/性能模型，校准集校准兜底与容差，测试集只验证；不要用测试数据补规则后仍声称原测试为独立。direct 阶段数据已有可靠标签时可绕过 M3；kernel 训练也可直接使用可靠底层 Shape/时延，不必等待完整高层映射。产物是版本化 mapping/model/fallback/tolerance/hardware manifest。

### 新图预测 predict.py

`M1 → M3.apply（kernel/auto） → M4 → M6`；加载指定知识库版本，绝不临时训练或读取新图实测数据。输入 ONNX、input_spec、device、execution context、mode；输出每个 OP、Stage、E2E、nominal/safe、覆盖、异常、适用域；仅有参考真值时运行 M9。

### 部署规划 plan.py

`M1/M3/M4/M6 → M7 → M8 → 变换后的图重新进入 M1/M3/M4/M6/M7`。从单卡开始，各硬件独立求解；仅对低 p 无可行方案的长度扩展；同 p 候选比较，区间不可行空洞单独标注。只使用实际支持的模板及硬件配置；p=8 不行返回无可行或待验证，区分数据不足与已证实不可行。输出策略表和可查询 JSON，不把未验证策略推荐为生产安全。

建议集成命令（实现后必须真的运行）：
```bash
python -m pytest -q
python train.py --demo --out outputs/integration/train
python predict.py --demo --knowledge outputs/integration/train/knowledge --out outputs/integration/predict
python plan.py --demo --knowledge outputs/integration/train/knowledge --out outputs/integration/plan
```
`--demo` 应由主 Agent 统一使用共享合成 fixture，生成所有必需输入；真实模式另接受 `--config` 与数据路径。CLI 名称是实施合同，并非现成工具命令。

## 7. 集成验收与最终交付

- 每个模块独立 --demo 运行成功，pytest 可单独指定 Mx/tests，README 有输入/过程/输出说明与实际结果；不依赖其他模块已生成输出。
- 集成训练保存映射、模型、兜底和容差，预测阶段可在无 raw profiling 的情况下加载版本化产物并预测新 ONNX（含未测长度）。使用真实模型输出，不允许集成入口硬编码期望数字；stub 仅用于明确标注的单元测试。
- 至少一个合成 1:1、1:N、映射缺失、未知类别、外推、容差超过 SLO、并行度逐级选择、非单调长度边界、非法模板的回归测试。
- 输出各模块覆盖、误差、运行时间、限制及失败原因；记录实际测试数量与结果，不承诺未验证的精度。
- 报告代码复用清单：直接调用库/复制或改编第三方代码/仅参考思想，逐项区分。记录 commit 和许可（若引用源码）。
- 最终交付 README、模块 README、可运行代码、测试、fixtures 生成器、产物 manifest、整体实验报告；真实数据接入说明，列明需要用户/内网 Agent 提供的字段和缺失处理。若 NPU、真实 Profiling 或 Codex 子代理能力不可用，明确说明，不伪造运行结果。

## 8. 实施优先级

P0：合同、M1/M2/M3/M4、M5/M6 双层基础预测、三级数值兜底、配置容差、模块单测。P1：独立校准、M9 消融、M7/M8 合成闭环和语义验证。P2：内网实际 GR 910C 数据接入、阶段时延归属、边界附近补测、已有 TP/CP 验证。P3：GenZ 可复用接口深度接入、910B3、混合并行及真实未知算子泛化。OM 编译优化、通用 N:M 映射、任意模型自动并行不作为本次交付要求。
