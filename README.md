# anchor-rank

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

仓库：<https://github.com/Lucky-Dice/anchor-rank> · 问题反馈：<https://github.com/Lucky-Dice/anchor-rank/issues>

**用一组带分数的参考锚点，把 LLM 裁判的“打分”变成可校准、可解释、可复核的锚点定位。**

纯 Python 标准库实现（Python 3.9+，零第三方运行依赖），MITNC-1.0（MIT + No Claude）源码可用协议，与具体业务和领域无关。

## 问题定义

让大模型直接给文本打绝对分（1–10 分制）时，在**没有明确评分量表、评分细则缺失**的宽泛场景里，分数经常会坍缩到少数几个整数（例如大量样本集中在 7、8 分），档位之间拉不开差距，分数分布熵很低，和真实质量排序的相关性也随之下降。这类场景在真实评测中很常见：开源项目文档、技术帖子、产品说明、简历片段等，往往只有“整体质量”这种模糊标准。

anchor-rank 的做法是换一种提问方式：

1. 准备一小组**带已知分数（档位）的参考文本**，称为锚点（anchor）；
2. 把待评文本和锚点做**双向交换比较**（候选在前 / 锚点在前各问一次），只有两次结论一致才判胜负，用来抵消位置偏好；
3. 用结构化定位策略（默认“先粗后细”，另提供修复后的二分定位）把候选放到量表上的一个位置，输出**估算分数、可信区间、平局/锁定状态与完整比较路径**；
4. 锚点本身可能标错分——用 **`AnchorCalibrator` 自校准**，以相邻档位交叉比较 + 冲突率 + Bradley-Terry 诊断，剔除自相矛盾的脏锚点。

## 适用边界（请先读）

- **适用**：没有明确评分细则、只有粗档位或主观“整体质量”标准，且直接绝对打分容易出现分数坍缩或区分度不足的排序/定位任务。
- **不建议用于已有成熟评分细则的标准化考试作文评分**（例如雅思写作、托福写作等）。这类场景应直接使用官方评分细则与训练有素的评分员；anchor-rank 不内置任何领域评分规则，也不应被当作官方细则的替代品。
- 锚点质量决定上限：原始锚点标分越乱，越需要先做自校准；校准只能纠错，不能凭空创造区分度。
- 定位结果依赖底层模型能力与提示词模板；不同模型、不同领域之间的锚点池不要直接混用。
- 输出的是量表上的一点与区间，不是“客观真值”；平局率与锁定率应作为诊断信号一并查看，而不是只看平均分。

## 安装

```bash
pip install .            # 或开发模式：pip install -e ".[dev]"
# 或直接从 GitHub 安装 v0.3.0：
pip install "git+https://github.com/Lucky-Dice/anchor-rank.git@v0.3.0"
```

要求 Python >= 3.9。运行时依赖为空。

## 十行快速上手

```python
from anchor_rank import Anchor, AnchorPool, OpenAICompatibleClient, Sample, ScoreScale, AnchorRankEngine, summarize_path

scale = ScoreScale(1.0, 10.0, 1.0, decimals=0, unit="point")
anchors = [Anchor("a2", "典型的初级文档……", 2.0, "tier1"), Anchor("a4", "结构完整的普通文档……", 4.0, "tier2"),
           Anchor("a6", "覆盖安装与示例的优质文档……", 6.0, "tier3"), Anchor("a8", "体系完整、示例丰富的文档……", 8.0, "tier4")]
client = OpenAICompatibleClient("https://your-endpoint/v1", "sk-...", "your-model")
engine = AnchorRankEngine(client, AnchorPool("docs", anchors), scale,
                          dimension="开源项目文档的整体质量与实用性")
result = engine.rank(Sample("cand-1", "待评审的项目 README 文本……"))
print(result.predicted_score, result.interval, result.locked, result.tied, result.calls)
print(summarize_path(result, scale))
```

`AnchorRankEngine` 默认使用 `CoarseToFineRanker`（先粗后细）与带简短理由的 JSON 判决。

## 核心概念

| 组件 | 作用 |
| --- | --- |
| `Sample` | 待定位文本；可选 `label` 仅用于离线评测，绝不会进入提示词 |
| `Anchor` / `AnchorPool` | 带已知分数的参考文本；同一分数档可放多个锚点，按样本 id 稳定轮换 |
| `ScoreScale` | 有限分数网格（如 1–10 分、步长 1），负责裁剪、对齐与标签 |
| `OpenAICompatibleClient` | 仅用标准库的 `/chat/completions` 客户端，带瞬时错误重试、空回复重试与 token 统计 |
| `TemplatePrompter` | `{{placeholder}}` 模板渲染，业务方自带提示词模板，可白名单暴露标量元数据 |
| `BidirectionalComparator` | 双向交换比较；默认“先写 1–2 句简短理由，再给 JSON 判决”，`minimal=True` 可切回单字母极简模式 |
| `CoarseToFineRanker` | 默认策略：一次低成本粗档位定位 + 一次 2–4 个相邻锚点的局部排序（带理由） |
| `BinarySearchRanker` | 保留的二分定位器：平局时换同档另一锚点复核一轮，极端判决前做边界复核 |
| `AnchorCalibrator` | 锚点池自校准：稀疏相邻档位配对、冲突率过滤、Bradley-Terry 与清洗前后 Spearman 报告 |
| `AbsoluteScoringBaseline` | 直接绝对打分基线，适合作为对照 |
| `AnchorRankEngine` | 组装以上组件：`rank()` 纯排位，`diagnose()` / `suggest()` 单次后置修改建议 |

## 判决与定位行为

**双向交换去偏置**：每轮对同一锚点调用模型两次——正向候选在 A、锚点放 B，反向锚点放 A、候选放 B。两次都换算成“候选相对锚点”的胜负：两次都是 `win` 才记 `win`，两次都是 `loss` 才记 `loss`；一胜一负（顺序偏置）或任一次显式 `tie` 都记为 `tie`。

**默认判决：先理由、后结构化结论**。`BidirectionalComparator` 默认使用 `reasoned_system_prompt()`：模型先用 1–2 句短句写出该维度上的关键差异，再输出一行 JSON `{"winner": "A|B|tie", "reason": "..."}`；`parse_winner()` 同时兼容“理由 + 最终一行 `Verdict: A`”这类输出。旧的单字母极简输出仍保留为显式开关：`BidirectionalComparator(..., minimal=True)` / `AnchorRankEngine(..., minimal_comparisons=True)`，此时 `minimal_max_tokens=16`。

**默认定位：先粗后细（`CoarseToFineRanker`）**

1. 粗定位调用（`coarse_max_tokens=120`）：把分数档切成 `coarse_bands=4` 个连续粗档，模型输出粗档编号与一句短理由；
2. 局部排序调用（`local_max_tokens=240`）：围绕该粗档选取 2–4 个锚点（默认 `local_anchors=3`，优先档内高分、档内低分，再补相邻档），候选与每个锚点逐一比较，一次调用返回整组 `win/loss/tie` 与简短理由；
3. 落位：有胜有负 → 取“最高胜锚点”和“最低负锚点”的中点；有平局且无胜负 → 锁定平局档；只胜 → 以最高胜锚点向上外推一步；只负 → 向下外推一步；无法解析时回退到粗档中点。

**二分定位（`BinarySearchRanker`）**：在有序分数档上 O(log L) 轮定位。

- **平局复核（`tie_recheck=True`）**：单轮平局不再直接锁定档位，而是从同一档位换另一篇不同锚点复核一轮（`tie_recheck=True`、`replaces_anchor_id` 指向原锚点）；只有复核仍无法分出胜负，才锁定当前档位。该档没有第二篇锚点时直接锁定。
- **边界复核（`boundary_recheck=True`）**：候选即将向最高档之上 / 最低档之下外推时，先从边界档换另一篇锚点复核；同向才允许外推一步，否则锁定边界档（`boundary_blocked=True`）。
- 结果字段：`tie_recheck_triggered`、`tie_recheck_count`、`boundary_recheck_triggered`、`boundary_recheck_passed`、`boundary_recheck_count`、`boundary_blocked`。

### 策略对比

| 策略 | 调用次数/样本 | 词元量级 | 何时选它 |
| --- | --- | --- | --- |
| `coarse_to_fine`（默认） | 2 次（1 粗 + 1 局部；解析失败可各重试 1 次） | 约为基础绝对打分的 2–3 倍 | 想要带理由、可读的定位与稳定区分度，且希望成本可控 |
| `binary_search` | 约 2×⌈log₂L⌉ 次（双向交换；平局/边界复核另加） | 明显更高（随档位数对数增长） | 锚点档位多、更看重细粒度定位与严格对数轮次；有同档多锚点可复核 |
| `minimal=True`（`binary_search` 上显式开启） | 同上，但每次 completion 限 16 token | 低于带理由模式 | 只关心档位、不关心理由，且能接受模型在极简输出下偶尔误差更高 |

> 词元量级是设计目标与实测观察，不是保证值；实际成本取决于模板长度、锚点摘录长度（`local_excerpt_chars=1600`）和待评文本长度。

## 锚点自校准

原始锚点池常带有错误标注。`AnchorCalibrator` 只比较**原始标签相邻档位**的锚点对（复杂度 O(N) 量级而非 O(N²)），用与排位阶段相同的双向交换比较器给出判决，按冲突率筛选，并输出清洗前后一致性报告。

```python
from anchor_rank import AnchorCalibrator, BidirectionalComparator

comp = BidirectionalComparator(client, prompter)  # 默认带理由；也可 minimal=True
cal = AnchorCalibrator(
    comp, conflict_threshold=0.4, min_comparisons=2,
    max_opponents_per_side=2, min_keep_per_level=1, workers=4,
)
result = cal.calibrate(candidate_pool)     # 可传 cached_outcomes 复用历史判决
clean_pool = result.pool
report = result.report
print(report["kept_count"], report["removed_count"],
      report["adjacent_win_rate_before"], report["adjacent_win_rate_after"],
      report["spearman_before"], report["spearman_after"])
```

- **冲突度**：`conflict_rate = (conflict + 0.5 * ties) / comparisons`，其中 `conflict` 指“高档标签锚点输给低档锚点”。比较次数达到 `min_comparisons` 且冲突率超过阈值才进入剔除候选；每档至少保留 `min_keep_per_level` 篇。
- **一致性指标**：`adjacent_win_rate_before/after` 为相邻档位对中“高档锚点获胜”的比例；`spearman_before/after` 为 Bradley-Terry 隐含强度排序与原始标签排序的 Spearman 相关；报告另含逐锚点统计、逐档位胜率、配对明细与 token/调用成本。
- 便捷入口：`calibrate_anchors(comparator, pool, **kwargs)`；底层 `bradley_terry(outcomes, ids, iterations=200)` 与 `spearman_correlation(xs, ys)` 可单独使用。
- 返回的 `CalibrationResult` 含 `pool`、`kept_ids`、`removed`、`report`；`result.to_dict()` 即完整 JSON 报告。

## 命令行（JSONL 驱动）

安装后提供 `anchor-rank` 命令（也可 `python -m anchor_rank`）。输入输出均为每行一个 JSON 对象的 JSONL，不绑定任何业务；模型凭据通过参数或环境变量 `ANCHOR_RANK_BASE_URL` / `ANCHOR_RANK_API_KEY` / `ANCHOR_RANK_MODEL` 提供，评估标准通过 `--dimension`（或 `ANCHOR_RANK_DIMENSION`）提供。

```bash
# 1) 自校准：清洗带噪锚点池，并保存完整报告
anchor-rank calibrate --anchors pool.jsonl --out pool_clean.jsonl --report calib.json \
  --model your-model --base-url https://your-endpoint/v1 --dimension "文档整体质量"

# 2) 排位：默认 coarse_to_fine；加 --diagnose 额外产出修改建议
anchor-rank rank --anchors pool_clean.jsonl --samples samples.jsonl --out results.jsonl \
  --model your-model --base-url https://your-endpoint/v1 --dimension "文档整体质量" \
  --scale-min 1 --scale-max 10 --step 1

# 3) 二分定位 + 带理由判决（或加 --minimal 切到单字母极简模式）
anchor-rank rank --scheduler binary_search --anchors pool_clean.jsonl --samples samples.jsonl \
  --out results_bs.jsonl --model your-model --base-url https://your-endpoint/v1 --step 1
```

- 锚点 JSONL：`{"id": "a2", "text": "...", "score": 2, "label": "tier1"}`；样本 JSONL：`{"id": "s1", "text": "..."}`（可带 `label`、`metadata`）。
- 量表边界默认由锚点池推断，可用 `--scale-min` / `--scale-max` / `--step` / `--decimals` 覆盖。
- `--metadata-key prompt` 可把 `metadata.prompt` 暴露给自定义模板。
- `calibrate` 失败时默认记录并继续，`--strict` 改为立即报错。

## 后置诊断（可选）

`engine.rank(sample)` 只做排位，`RankingResult.total_tokens` / `calls` 仅统计纯排位。需要修改建议时再调用 `engine.diagnose(sample, result)`（别名 `suggest`；组合入口 `rank_and_suggest`）：在定位结果附近取至多 `max_diagnostic_anchors=2` 篇锚点（`diagnostic_anchors`），发起 1 次诊断调用（解析失败最多重试 1 次，可解析失败不抛出而记录在 `suggestion_error`）。成本字段拆分：`total_tokens`、`diagnostic_total_tokens`、`grand_total_tokens`、`suggestion_calls`、`suggestion_prompt_tokens`、`suggestion_completion_tokens`。

`TemplatePrompter(..., metadata_keys=("prompt",))` 可在模板中通过 `{{sample_prompt}}`、`{{anchor_prompt}}` 注入任务原文；诊断模板可使用 `{{neighbor_block}}` 获取相邻锚点摘录。

## 从 0.2.0 迁移

- 默认比较方式从“强制单字母”改为“先简短理由、后 JSON 结论”；需要旧行为请显式传 `minimal=True`（比较器）或 `minimal_comparisons=True`（引擎/CLI `--minimal`）。
- 默认排位器从二分改为 `CoarseToFineRanker`；需要二分请传 `scheduler="binary_search"`（引擎/CLI `--scheduler binary_search`）。旧名 `BinarySearchScheduler` 保留为别名。
- `BinarySearchRanker` 新增平局换锚点复核（默认开启）；`RankingResult` 新增 `tie_recheck_triggered`、`tie_recheck_count`、`coarse`、`local_verdicts` 等字段。
- 瑞士轮 / 淘汰赛仍为预留接口（`SwissSystemScheduler`、`TournamentScheduler`）。

## API 清单

`anchor_rank` 顶层导出（`__version__ == "0.3.0"`）：

- 数据结构与量表：`Sample`, `Anchor`, `AnchorPool`, `OrderJudgment`, `ComparisonResult`, `RankingResult`, `AbsoluteScoreResult`, `Outcome`, `ScoreScale`
- 模型适配：`LLMClient`, `LLMResponse`, `LLMError`, `LLMHTTPError`, `LLMResponseError`, `OpenAICompatibleClient`, `default_system_prompt`, `reasoned_system_prompt`, `minimal_system_prompt`
- 提示词与解析：`PromptTemplates`, `TemplatePrompter`, `render_template`, `format_neighbor_anchors`, `format_coarse_bands`, `format_anchors_for_ranking`, 默认模板 `DEFAULT_COMPARISON_TEMPLATE` / `DEFAULT_ABSOLUTE_TEMPLATE` / `DEFAULT_MINIMAL_COMPARISON_TEMPLATE` / `DEFAULT_DIAGNOSTIC_TEMPLATE` / `DEFAULT_COARSE_TEMPLATE` / `DEFAULT_LOCAL_RANKING_TEMPLATE`, 解析函数 `parse_winner`, `parse_minimal_winner`, `parse_suggestions`, `parse_coarse_band`, `parse_local_ranking`
- 比较器 / 调度器 / 基线：`BidirectionalComparator`, `ComparisonParseError`, `RankingScheduler`, `RankingError`, `CoarseToFineRanker`, `BinarySearchRanker`, `BinarySearchScheduler`, `SwissSystemScheduler`, `TournamentScheduler`, `DEFAULT_SCHEDULER`, `SCHEDULER_REGISTRY`, `create_scheduler`, `make_coarse_bands`, `AbsoluteScoringBaseline`, `BaselineParseError`
- 自校准：`AnchorCalibrator`, `CalibrationResult`, `calibrate_anchors`, `bradley_terry`, `spearman_correlation`, `pair_key`
- 编排：`AnchorRankEngine`, `summarize_path`

## 离线单元测试

全部测试使用本地 fake 客户端，不访问网络，Python 3.9–3.12 均可运行（CI 见 `.github/workflows/ci.yml`）：

```bash
python -m unittest discover -s tests -v
```

当前共 **116 项** 离线测试全部通过，覆盖：分数网格与对齐、锚点池轮换、带理由判决解析与重试、极简单字母 opt-in、先粗后细两阶段落位（胜/负/平局/区间/粗档回退/解析重试）、二分平局换锚复核与边界复核、双向交换去偏置、锚点稀疏配对与脏锚点剔除、Bradley-Terry 与 Spearman、后置诊断成本拆分、`calibrate` / `rank` 两个 CLI 子命令（含输出文件与退出码）等。

## 目录结构

```
anchor-rank/
├── .github/workflows/ci.yml   # Python 3.9–3.12 离线单测 + CLI 冒烟
├── CHANGELOG.md
├── LICENSE                    # MITNC-1.0
├── pyproject.toml
├── README.md
├── src/anchor_rank/
│   ├── __init__.py            # 顶层导出与 __version__
│   ├── __main__.py            # python -m anchor_rank
│   ├── cli.py                 # anchor-rank calibrate / rank（纯标准库）
│   ├── models.py              # 数据结构
│   ├── scale.py               # 分数网格
│   ├── llm.py                 # /chat/completions 适配与系统提示词
│   ├── prompts.py             # 模板与渲染
│   ├── parsing.py             # 模型输出解析
│   ├── comparator.py          # 双向交换比较器（默认带理由）
│   ├── scheduler.py           # CoarseToFineRanker / BinarySearchRanker
│   ├── calibration.py         # 锚点自校准
│   ├── baseline.py            # 绝对打分基线
│   └── engine.py              # 编排：rank / diagnose
└── tests/                     # 离线单元测试（unittest，116 项）
```

## License

MITNC-1.0（MIT + NO CLAUDE License），见 [LICENSE](LICENSE)；协议原文与使用说明见 [the-shop/mitnc](https://github.com/the-shop/mitnc)。

该协议对除 Anthropic, PBC 及其关联方、代表其行事的人员与自动化系统以外的任何人都保持 MIT 式宽松授权。由于定向排除了特定主体，它属于源码可用（source-available）协议，不是 OSI 定义的开源许可，也不是 FSF 自由软件许可。
