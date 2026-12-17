# GR Analyzer 内网验证任务书 · 真实 GR 模型与昇腾 910C

请检出包含本任务书的 main 分支版本，确认仓库中存在 `operator_registry/` 和 `compare_onnx.py`。执行人是有内网数据和设备使用权限的 Agent。先记录实际检出的提交，若接口变化，以检出版本的代码为准并列出差异。

**任务目标**　用可复查的证据回答三个问题。

1. 在目标环境能否从干净代码重现合成 Demo？
2. 对同一版本的 GR，ONNX 节点能否和 PyTorch Eager + CANN 的 910C 实例事件可靠对应？能覆盖多少耗时？
3. 在未参与拟合和校准的长度上，预测误差、保守时延覆盖率及 SLO 边界如何？哪些结论仍需补测？

**交付边界**　先完成单模型、单卡、固定 dtype 和固定执行模式。多卡验证另列。公开仓库只用于拉取。模型、权重、输入、trace、派生特征、日志、知识库、报告与改动均保存在获批内网位置。不得把它们推送到公开 GitHub、粘贴到外部服务或写进公开 Issue。禁止将合成记录改标为真实记录。无设备时继续做离线解析与已授权数据回放，明确列出未验证项。

## 1. 拉取与环境复现

以下命令在 Bash 中按顺序执行。内网不能直连时，用获批镜像或经核验的离线源码包和 wheel 目录。不要绕过网络策略。记录源提交和离线包校验值。

```bash
set -euo pipefail
git clone https://github.com/easebreaker/GR-Analyzer.git
cd GR-Analyzer
git rev-parse HEAD
git status --short
python3 -V
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check
mkdir -p outputs/audit
git rev-parse HEAD > outputs/audit/commit.txt
python -m pip freeze > outputs/audit/packages.txt
```

- 分析环境使用 Python 3.9–3.12。锁文件来自 macOS arm64、Python 3.9.6。Linux 或不同 Python 缺包时，在独立环境按 [pyproject.toml](pyproject.toml) 的直接依赖从内网源安装，记录平台、最终版本和偏差。离线可将安装行换为 `python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements.lock`。
- 采集环境沿用已验证的 GR 运行镜像。记录设备型号、驱动与固件、CANN、PyTorch、torch_npu、采集器版本及其兼容性证据。不要把分析环境的依赖覆盖到采集环境。
- 每次运行用新目录。`verify.sh` 固定写入 `outputs/demo` 与 `outputs/integration`，重跑前在内网归档旧结果。以下路径均相对于仓库根目录。

## 2. 合成基线与验收

```bash
mkdir -p outputs/audit
sh verify.sh 2>&1 | tee outputs/audit/demo.log
python - <<'PY'
from common.io import read
from math import isclose
def result(name):
    return read("outputs/" + name + "/result.json")
for i in range(1, 10):
    assert read(f"outputs/demo/M{i}/report.json")["synthetic"] is True
assert len(result("demo/M1")["nodes"]) == 5
assert sum(e["duration_us"] for e in result("demo/M2")["kernel_events"]) == 26
assert len(result("demo/M3")["specs"]) == 6
assert result("demo/M3")["coverage"]["time_coverage"] == 1
assert isclose(result("demo/M6")["safe_e2e_us"], 31.9)
assert result("demo/M7")["safe_max"] == 40
assert isclose(result("integration/predict")["e2e_us"], 68)
assert result("integration/held_out")["fallback_counts"]["L3"] == 1
rows = result("integration/plan")["devices"]["cpu_sim"]["intervals"]
assert [r["p"] for r in rows] == [1, 2, 4, 8]
print("Synthetic baseline OK")
PY
```

原始基线为 26 项测试通过，加入注册表等改动后本地通过 47 项测试，M1–M9、fallback、tolerance 和三条入口均成功。对照 [实验报告](EXPERIMENT.md)。M6 独立示例 29 μs 加 10% 手工容差后为 31.9 μs。M7 的 45/40 是独立函数的名义和保守边界。上述数值只用于检查程序行为。

若失败，记录首条失败命令、退出码、版本和最小复现。用 `python -m pytest -q M3_mapping/tests` 等命令隔离问题。保留原始失败记录，禁止修改真值迎合输出。可并行清点真实数据，基线未通过时不签发真实精度结论。

## 3. 冻结实验与数据来源

### 3.1 先做一个训练长度的试采

建立本次内部工作目录。下文示例取 L=16 试采、L=192 留出。若业务长度不同，同步替换命令、文件名、配置和分组。

```bash
export D=data/raw/gr01
export O=outputs/gr01
mkdir -p "$D"/{original,profiles,model} "$O"/{audit,evidence}
git check-ignore "$D/run.yaml" "$O/report.md"
```

| 内网准备项 | 检查和记录 |
|---|---|
| `$D/model/gr.onnx` | 原始导出文件及外部权重，记录哈希、opset、输入输出名、动态维、模型版本和导出参数 |
| `$D/original/` | 原始 910C trace、实例表、算子关联记录、采集配置和计时日志，只读保留 |
| `$D/profiles/` | 经适配的逐次 ProfileRun，每文件一次完整测量，禁止混入汇总文件 |
| `$D/run.yaml`、`$D/stages.yaml` | 冻结上下文、拆分、阶段名与节点 ID，保留配置哈希 |
| `$O/evidence/` | 对齐证据、测量统计、异常清单、适配器版本及补丁 |

**图与执行一致性**　使用内网 GR 的正式导出流程。让同一权重、同一输入、同一推理模式的 Eager 与 ONNX 在授权环境做数值比对，记录输出形状、最大绝对和相对误差、容差依据和结论。若自定义算子阻塞 ONNX 执行，记录可核验的中间张量和缺口。图结构检查通过不能替代语义验证。

**长度定义**　明确 L 对实际输入的含义，固定 batch、其他动态维、padding、稀疏度、缓存状态和输入分布。CLI 的 `--length` 只覆盖符号 `L`。若使用其他符号，通过 length_axis 指定实际输入和轴并核对绑定。分别解析两个合法长度，检查目标张量确实变化。静态图不得仅修改配置就当作多长度图。

**建议采样设计**　先用一个训练长度走通第 4、5 节，再扩大到多长度。可从 8 个训练、2 个校准、2 个测试长度开始，每长度预热 10 次、有效重复 20 次，按稳定性和资源预算调整并记录。以上是起步建议。高分位延迟验收需要足够的独立样本。所有重复按 L 整组划分。边界补测、外推和新模型另存，不加入本轮拟合。预先确定 SLO、时延统计口径、误差与覆盖率目标。未收到业务阈值时只报告观测值。

### 3.2 910C 采集要求

1. 优先复用已有测定。若需新采集，先核验设备空闲及资源授权，用内网已验证的 PyTorch Eager + CANN 入口和对应版本的 msprof 或 torch_npu profiler。保存实际命令、版本、采集窗口、过滤条件，不能假设某个版本的列名。
2. 每次只测一次定义明确的推理窗口。完成预热，固定同步边界，记录主机端从开始到设备完成的 E2E。明确是否含预处理、拷贝和排队。另跑关闭 profiler 的对照估算采集扰动，不能把另一轮测量冒充同一次事件的 E2E。
3. 保留 rank、stream、任务实例、起止时间、输入输出 shape、dtype、算子调用栈或来源 ID。记录并区分计算、搬运、通信、同步及空隙。异步提交时间不能直接作设备执行时延。不得跨 rank 直接比较时间戳。
4. 只有明确不重叠的独立开销才加入 gap 和 boundary。禁止用测试集 E2E 减去 Kernel 总和来回填开销。多流重叠或多 rank 时仅做诊断，保留所有事件，在预测配置声明 `multi_stream: true` 或 `overlap: true`，不能据此认证串行边界。

### 3.3 静态与动态 ONNX 配对实验

为同一权重和相同推理条件导出一份动态 ONNX、每个测试长度一份静态 ONNX。完整训练还需覆盖训练和校准长度。记录导出选项、动态轴、文件及外部权重哈希。静态导出应来自模型实际固定输入的导出流程。仓库中自动特化的静态小图仅用于合成验证。

在第 6 节的配置中加入下列字段，按实际文件和序列轴替换。两条路径应使用相同的输入协议、阶段定义和可追溯的节点名。完整训练要求 graph.name 与测量的 graph_id 一致。若发生融合或重命名，先记录差异并核对来源，不能仅为通过校验而改 ID。

```yaml
graph_mode: dynamic
onnx: data/raw/gr01/model/gr.onnx
static_onnx: "data/raw/gr01/model/gr_{L}.onnx"
length_axis: {input: tokens, axis: 1}
```

```bash
python compare_onnx.py --config "$D/run.yaml" --shapes-only --out "$O/shape-check"
# 完成第 4–6 节的采集与预检后，用此命令一次完成两条路径的基线训练。
python compare_onnx.py --config "$D/run.yaml" --out "$O/paired"
```

1. 先查 comparison.csv 的 exported_complete、recovered、still_missing 和 incomplete_ops。只比较双方均成功解析的长度，报告缺文件或不匹配的长度。用 result.json 的 differences 核对节点、依赖、属性、输入输出维度和 dtype。另用相同真实输入比对 Eager、动态和静态模型的输出。结构一致不证明数值等价。
2. 两端用相同的设备事件、训练拆分和评估协议。将动态和静态的 shape 完整率、未映射节点、L2/L3 比例、留出 MAE、MAPE、容差覆盖率和解析耗时并列。mapping_coverage 为可应用规则的节点占比，不能代替归属准确率。未补齐时不要从另一条路径或测试事件填形状。缺标签只交付结构对照。
3. 使用 `$O/paired/static/knowledge` 和 `$O/paired/dynamic/knowledge`，分别给 predict.py 与 plan.py 加对应的 `--graph-mode static` 或 `--graph-mode dynamic`，分目录保存结果。比较边界与卡数，注明待验证点。根据误差与维护成本给出选择依据，单独列出需要静态补导的长度及关键节点。

## 4. 适配原始 Profiling

以 [ProfileRun 样例](data/fixtures/profile.json)、[字段合同](common/schemas.py)、[M2 解析器](M2_profiling/parser.py) 为准。内网 Agent 负责将厂商原始记录转换为如下结构。以下是**字段示意**，占位符和 null 必须按真实证据处理，不可直接作为训练样本。

```json
{
  "schema_version": "0.1",
  "run_id": "L16-r001",
  "context": {
    "run_id": "L16-r001", "model_id": "gr-v1", "graph_id": "<ONNX graph.name>",
    "device_id": "910C", "execution_mode": "eager", "dtype": "float16",
    "software_version": "<冻结的软件栈标识>", "parallel_degree": 1,
    "strategy": "serial", "input_spec": {"L": 16}, "synthetic": false
  },
  "kernel_events": [{
    "event_id": "<实例 ID>", "kernel_type": "<真实 Kernel 类型>",
    "shape": null, "dtype": "float16", "duration_us": null,
    "start_us": null, "end_us": null, "rank": 0, "stream": null,
    "core_type": null, "correlation_id": null, "reason": "待从原始记录核验"
  }],
  "op_events": [], "stage_events": [],
  "gap_us": null, "boundary_us": null, "e2e_us": null
}
```

- 推荐输出单位统一的 JSON。时间全部转为 μs，保留原始单位及转换因子。M2 的 `format.unit` 会对全部时间统一缩放，混合单位先在适配器中处理。CSV 的 `aliases` 方向是标准字段到原列名，`shape` 列用 JSON 字符串。CSV 单独缺少运行上下文时传 `--context`；集成训练可用 `profiles` 列表中含 `path` 和 `context` 的对象。
- `shape` 是按输入再输出排列的二维数组，例如 `[[16,4],[4,8],[16,8]]`。缺失用 null 并附原因，禁止从希望得到的匹配结果反推。逐实例 ID 在 rank 内唯一，跨文件 `context.run_id` 全局唯一。检查负值、非有限值、事件重复、时长与起止差、截断窗口及样本丢失。
- `correlation_id` 需有从 Eager 调用到 ONNX 节点名或元数据来源 ID 的可审计关联。保留原始 ID 和转换表。禁止仅按执行顺序分配 ID。融合、分解、歧义和未知算子单独统计。
- 有独立标签才写 `op_events` 中的 `node_id,duration_us` 或 `stage_events` 中的 `stage_id,duration_us`。每次运行同一 ID 只保留一个可解释的完整标签。缺 OP 标签时无法验证直接 OP 拟合。只有 count/total_time 时可核对总量，不能验证实例映射。缺 E2E 不能计算对应精度、覆盖率或 SLO 违反率。

## 5. 单样本联调，定位第一处不匹配

先运行 M1 取得实际节点，再编写 `$D/stages.yaml`。格式如 `{"A": ["node_0"], "B": ["node_1"]}`，以实际节点 ID 替换。阶段必须互斥，检查未归属节点。第二次解析时使用正式阶段配置。

```bash
python -m M1_graph.run --input "$D/model/gr.onnx" --length 16 --out "$O/inventory"
```

```bash
python -m M1_graph.run --input "$D/model/gr.onnx" --length 16 --stages "$D/stages.yaml" --out "$O/M1"
python -m M2_profiling.run --input "$D/profiles/L16-r001.json" --out "$O/M2"
python -m operator_registry.run --input "$O/M2/result.json" --out "$O/registry"
python -m M3_mapping.run --input "$O/M1/graph.json" --profile "$O/M2/result.json" --out "$O/M3"
python -m M4_features.run --input "$O/M1/graph.json" --profile "$O/M2/result.json" --out "$O/M4"
```

| 模块 | 复核证据 | 不满足时如何处理 |
|---|---|---|
| M1 | `graph.json` 的 graph_id、节点、依赖、dtype、阶段、unresolved_shapes | 外部权重、静态维或自定义域导致解析失败时保留最小复现 |
| M2 | 原始表和 `result.json` 的事件数、已知时延和、重复数、缺字段、warnings | 逐列核对单位与别名，确认没有跨轮拼接 |
| M3 | records、rules、specs、unresolved_nodes 和节点、时间覆盖率 | 从最耗时的未匹配事件开始人工核验，记录歧义和不支持原因 |
| M4 | 特征、缺失特征、单位和上下文 | 手算至少一个矩阵乘及一个实际高耗时算子，区分逻辑字节与实测 HBM 流量 |

**映射的限制**　默认域 MatMul→MatMulV3、Add、Sigmoid、Mul 及尾部 Cast 仅供合成示例。先检查 registry/report.md 和 candidates.json，分别记录名称、类别、提取器的实例和时延覆盖率。真实 Kernel 需按[注册表说明](operator_registry/README.md)核验设备和软件版本，填入含 onnx_op 的一对一绑定，再从 M2 重跑。有来源 ID 时优先核验。缺关联时在单 Rank 单流按语义、形状、dtype 和依赖尝试推断。对实际 GR 的融合或其他 Kernel 名称，低覆盖本身是有效发现。需要新增适配时先保留基线，再在内部工作副本加证据、正反例和回归测试。禁止为提高覆盖率直接改名强配。

**缺关联盲测**　选择已有独立关联证据的训练样本，按下列命令做对照。第二条仅在内存中屏蔽 ID。报告 blind_reference_nodes（基线已关联节点数）、blind_compared（可比较的推断数）、blind_exact（事件 ID 和顺序完全一致的数量）。分开报恢复率和正确率，分母为零时记 N/A。无关联样本可报告推断覆盖率，不能将其视为真实准确率。抽查相同形状的重复层、分支、紧邻 Cast 和高耗时任务。推断规则不能直接认证 SLO。

```bash
python -m M3_mapping.run --input "$O/M1/graph.json" --profile "$O/M2/result.json" --linked-only --out "$O/M3-linked"
python -m M3_mapping.run --input "$O/M1/graph.json" --profile "$O/M2/result.json" --mask-links --out "$O/M3-blind"
```

**进入训练的条件**　至少有可用特征与可靠时延标签。映射不足可单独验证 Kernel 回归或有标签的直接 OP 路径。没有可用标签就停止拟合并提交缺口表。若只有默认估值，标为流程可运行、精度未验证。

## 6. 冻结配置、训练与留出验证

试采通过后扩大采样。将下列模板保存到 `$D/run.yaml`，替换软件栈、模型、dtype、合法长度、目标和开销。`1000` μs 仅演示 SLO 字段，`100` μs 和 25% 为经验兜底示例。零开销仅适用于已确认该项为零的实验，未测时如需零假设须在报告中标为未校准并禁止据此判定部署。

```yaml
synthetic: false
onnx: data/raw/gr01/model/gr.onnx
stages: data/raw/gr01/stages.yaml
profiles: data/raw/gr01/profiles/*.json
format: {unit: us}
split:
  train: [8, 16, 32, 48, 64, 96, 160, 256]
  calibration: [24, 128]
  test: [192, 224]
context:
  model_id: gr-v1
  device_id: 910C
  execution_mode: eager
  dtype: float16
  software_version: "<冻结的软件栈标识>"
  parallel_degree: 1
  strategy: serial
  input_spec: {L: 192}
  gap_us: 0
  boundary_us: 0
  communication_us: 0
  sync_us: 0
  multi_stream: false
  overlap: false
fallback: {default_us: 100, local_margin: 0.25}
hardware:
  - device_id: 910C
    strategies: []
    allow_estimates: false
lengths: [8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]
slo_us: 1000
```

以下预检按上述单卡、单一输入协议执行。先检查原始样本与设备来源，脚本只核对字段和分组。对多输入模型另行固定非 L 的维度并审查。真实 E2E 全流程缺失时记录失败原因，降级为有标签的分层实验。

```bash
python - <<'PY'
import os, glob, math
from collections import Counter
from common.io import read
from common.schemas import validate
from M1_graph.parser import parse_graph
c = read(os.environ["D"] + "/run.yaml")
assert c["synthetic"] is False
ctx = c["context"]
assert "<" not in ctx["software_version"]
grid = sum(c["split"].values(), [])
assert len(grid) == len(set(grid)) and all(c["split"].values())
ids, counts = set(), Counter()
graph = parse_graph(c["onnx"], ctx["input_spec"], read(c["stages"]))
for path in sorted(glob.glob(c["profiles"])):
    p = read(path)
    x = validate("Context", p["context"])
    assert x["synthetic"] is False and x["graph_id"] == graph["graph_id"], path
    for k in ("model_id","device_id","execution_mode","dtype","software_version","parallel_degree","strategy"):
        assert x[k] == ctx[k], (path, k)
    assert x["run_id"] and x["run_id"] not in ids, path
    ids.add(x["run_id"])
    L = x["input_spec"]["L"]
    assert x["input_spec"] == dict(ctx["input_spec"], L=L), path
    counts[L] += 1
    assert p["e2e_us"] is not None and math.isfinite(p["e2e_us"]) and p["e2e_us"] > 0, path
    assert p.get("kernel_events") or p.get("op_events") or p.get("stage_events"), path
assert set(counts) == set(grid), (counts, grid)
print("runs per length", sorted(counts.items()))
PY
```

训练只运行一次基线。`train.py` 会读取三个分组，并在同次运行中输出测试指标，故必须在运行前冻结规则开发方案和阈值。训练内按 L 选模，独立校准集拟合系数与容差。测试结果若用于调整实现，需要新的未见测试集。不得多次挑选最优测试结果。

```bash
python train.py --config "$D/run.yaml" --out "$O/train" 2>&1 | tee "$O/audit/train.log"
K="$O/train/knowledge"
for mode in kernel direct auto; do
  python predict.py --config "$D/run.yaml" --knowledge "$K" --length 192 --mode "$mode" --out "$O/predict/$mode"
done
python predict.py --config "$D/run.yaml" --knowledge "$K" --length 192 --mode kernel \
  --reference "$D/profiles/L192-r001.json" --out "$O/check-ref"
python plan.py --config "$D/run.yaml" --knowledge "$K" --out "$O/plan"
```

- **M5**　核对 `knowledge/manifest.json` 的数据类型、哈希、split、环境，检查 `rules.json` 的 training_runs 仅含训练 ID。查看 `performance_models/store.json`、`curves.csv`、`fallback.json`、`tolerance.json`。按粒度和类别报告有效模型数与缺失原因。至少两个可用且不同的校准长度才可能得到路径容差，仍需独立评估。
- **M6**　比较无参照与带参照两次 Kernel 预测，核对 nominal、safe 和节点来源相同。`--reference` 需要已归一化的单次 JSON，手动再核对 dtype、模型哈希和计时窗口。对每个留出长度复查至少一次。记录未映射节点、L1/L2/L3 数量、外推与警告。`coverage` 是 L1 节点比例，不能用作 Kernel 映射率。直接模型兜底时不得再累加原节点的 Kernel。
- **异常验证**　在知识库副本屏蔽一条已知映射，使用对应模块的内存接口或独立测试验证回退，不篡改正式文件和哈希。另测一个合法外推长度和未知设备。检查时延有限非负、safe ≥ nominal，缺依据的结果必须列为待验证。若可用，另选不同 GR 图做跨图测试并单列结果。
- **M7/M8**　模板中的空策略列表只验证单卡。查看 `plan/result.json` 的 `devices → 910C → boundaries`、逐点 rows、`strategies.csv` 和 `traces.json`。分别记录 nominal_max、safe_max、continuous_prefix_max 和所有空洞。没有可认证点时保留 null，区分实际超时、数据不足和结构不支持。只对扫描网格下结论。
- **M9**　查看 `train/report.md`、`metrics.csv`、`result.json` 中的 experiments。四组为 kernel、direct、auto 和 kernel_without_overhead。最后一组去除 gap 与 boundary，不能将差异全部归因于容差。记录每组真实计入的路径和相同测试样本数，禁止把高层回退后的结果称为纯 Kernel 精度。

## 7. 真实数据必须补做的核验

1. **映射准确率**　[train.py](train.py) 的自动 Kernel 配对和映射真值比较只在合成分支执行。内网独立核对留出样本的调用链、事件 ID、类型、形状和顺序。用冻结规则的 `apply_rules` 产生候选，不能用测试事件重建规则再打分。抽查高耗时节点、1:1、1:N 和歧义例。记录确认正确数、判错数、无法裁决数。准确率分母为已裁决匹配，另报已匹配节点占比和归属实例时长占已知实例总时长的比例。所有事件按实例去重，后一比例不代表 E2E 占比。
2. **分层精度**　对可配对的 Kernel、OP、Stage、E2E 分别报告 N、MAE（μs）、MAPE、低估率、safe 覆盖率、平均额外容差和兜底分层误差。零实测值排除出 MAPE 并列出数量。可按 [M9 样例](M9_evaluation/examples/input.json) 构造同 ID、同粒度、同上下文的预测与真值对，用 `python -m M9_evaluation.run --input "$O/evidence/pairs.json" --out "$O/M9"` 计算。对齐使用独立样本键，保留预测与采集原始 ID。无真值用 N/A。
3. **波动与边界**　按长度报告重复次数、实测中位数、P95、异常值与剔除理由。区别逐次误差和按长度汇总误差。若业务要求 P95，单次回归值不能直接称作 P95。SLO 违反率分母为 safe 预测通过的留出样本数，分子为其中实测超时数，分母为零时填 N/A。对预测边界、前后相邻合法点和非单调空洞补测，按同一网格和业务统计量计算实测连续前缀、预测前缀与绝对差。补测不能回流本轮训练。
4. **多卡扩展**　现有 [M8](M8_parallel/README.md) 只处理特定双 MatMul 小图。真实 GR 不匹配时交付 `unsupported_template` 及差异清单。不得把 Attention 当作独立 token 切分。若已有内网 TP/CP 实现，先比对单卡与多卡输出，再对实际可用的 1、2、4、8 卡分别采集局部图、分片布局、通信量、同步、显存峰值和 E2E。仅对未满足的长度增加设备数。同卡数比较合法策略，报告最小实测可行卡数与预测差异。当前 `plan.py` 的多卡时延使用串行模型估计局部工作量，需独立实测或开发适配后才能判断多卡精度。

## 8. 内网交付与停止条件

把以下结构写入 `$O/report.md`，附可重放命令、配置快照、数据清单与哈希、适配脚本和测试、原始及修改后结果。每条结论链接到内部证据。失败项写明首个失败位置、已尝试办法和最小补充请求。禁止公开上传。

| 验证项 | 状态 | 必填结果 |
|---|---|---|
| 代码与合成基线 | 待填 | 提交 SHA、平台、依赖、测试数和 Demo 差异 |
| GR 语义与测量 | 待填 | 图版本、数值对齐、计时边界、采样分布和采集开销 |
| 映射与特征 | 待填 | 覆盖率、准确率分母、未匹配耗时前十及原因 |
| 留出预测 | 待填 | 各模式样本数、分层误差、低估和兜底、校准状态 |
| SLO 边界 | 待填 | 阈值及单位、统计口径、预测与实测区间、违反率 |
| 真实并行 | 待填 | 模板支持、数值一致性、通信与显存、实测卡数或阻塞原因 |

状态使用 **通过 / 未通过 / 阻塞 / 未验证**。分别给出程序可运行性、数据可用性、精度达标情况和部署证据。没有冻结业务门槛时精度达标填未验证。缺失真实测定、显存或部署证据时，不得给出生产安全承诺。最终列出优先级最高的三项修复或补测建议，并注明哪些是已证实原因、哪些仍是假设。
