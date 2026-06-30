# S+ 升级执行计划

> 三思维度：学术深度 | 工程规范 | 评估完备 | 报告表达 | 可实现性

---

## 第一思：现状诊断 — 当前代码到底差在哪

### 🔴 硬伤（不改不能算完成）
| 问题 | 文件 | 影响 |
|------|------|------|
| Dropout 未使用 | `models.py` | 过拟合 gap 大 (train 0.08 vs test 0.27) |
| `LayerNormlization` 拼写 | `models.py:65` | 暴露基本功 |
| `batch_generate` 无 EOS 中断 | `generate.py:58-67` | 浪费计算，生成含无效后缀 |
| 无随机种子 | `train.py` | 结果不可复现 |
| 报告损失表第 5/10/15 行为 "-" | 报告本身 | 不完整，减分项 |

### 🟡 软伤（不够好但不是错）
| 问题 | 文件 | 影响 |
|------|------|------|
| 贪心解码 | `generate.py` | 生成多样性差 |
| 固定学习率 | `train.py` | 收敛慢且不稳 |
| 仅用 Token Match 评估 | `evaluate.py` | 24.79% 说不清问题在哪 |
| 无验证集早停 | `train.py` | 可能过拟合回滚不了 |
| 硬编码路径/config dict | `configs.py` | 扩展困难 |

---

## 第二思：S+ 标准定义 — 评审到底看什么

对本科课程设计，"S+" 意味着 **超出课程预期**，具体标准：

1. **代码正确且规范**（40%）— 无 bug，命名规范，架构清晰
2. **结果有说服力**（30%）— 多维度评估，有对比组
3. **报告有深度**（20%）— 不仅是贴代码，有分析和思考
4. **有创新或额外工作**（10%）— 预训练微调、可视化、消融实验

**关键洞察**：评审老师不太在乎你的模型是不是 SOTA，他们在乎的是：
- ❌ "这人代码跑通了但不知道在干什么"
- ✅ "这人理解每个组件的作用，能分析好坏，能提出改进方向"

---

## 第三思：技术选型权衡

### 路径 A：死磕自建 Transformer（纯粹路线）
- ✅ 全部自己实现，学术上 harder
- ❌ 模型上限受限于 5.2M 参数，BLEU 很难过 15
- ❌ 与同类课程设计拉不开差距

### 路径 B：引入预训练模型（效率路线）
- ✅ 效果碾压（BLEU 轻松 > 20），报告对比度强
- ✅ 体现对前沿技术的跟进能力
- ❌ 需要额外依赖库，有环境兼容风险
- ❌ 工作量在于数据处理和适配，而非模型设计

### 推荐策略：A → B 递进
**先做好 A**（修复+优化自建 Transformer），**再补充 B**（LoRA 微调作为 ablation）。
这样报告里既有"从头实现"的扎实度，又有"进阶探索"的亮点。

---

## 第四思：执行顺序设计（为什么这样排）

```
核心逻辑：修复 → 优化 → 评估 → 扩展 → 呈现
              ↓         ↓        ↓        ↓
        现有代码稳定  效果明显提升  可信的指标  报告有话说
```

| 阶段 | 依赖 | 产出物 |
|------|------|--------|
| Phase 1 修复 | 无 | 干净的基线 |
| Phase 2 训练优化 | Phase 1 | 更好的模型 |
| Phase 3 解码 | Phase 2 | 更好的生成 |
| Phase 4 评估 | Phase 3 | 可信的指标 |
| Phase 5 LoRA | Phase 3 | 对比组 |
| Phase 6 可视化 | Phase 3-5 | 报告素材 |
| Phase 7 报告 | All | 最终交付 |

**为什么不先做 LoRA？**
如果先做 LoRA，自建 Transformer 的 bug 没修，两组对比不公平，而且一旦 LoRA 效果太好，你就不想回头修代码了。

---

## 第五思：风险清单

| 风险 | 概率 | 影响 | 对策 |
|------|------|------|------|
| 重训后效果反而变差 | 低 | 中 | Early Stopping + 保存最佳模型 |
| PyTorch 版本兼容（LoRA） | 中 | 高 | 先确认 torch 版本再决定是否做 LoRA |
| Beam Search 速度慢 | 中 | 低 | batch_size 减半，加进度条提示 |
| 评估脚本依赖包未安装 | 中 | 低 | 统一在 Phase 4 开头 pip install |
| 报告改不完 | 低 | 高 | 每天定时检查进度，预留缓冲日 |

---

## Phase 0：确认环境

```bash
# 确认 torch 版本（影响 LoRA 的 transformers 兼容性）
python -c "import torch; print(torch.__version__)"
# 确认能否用 GPU
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Phase 1：修复 Bug — 文件改动清单

### 1.1 `configs.py` — 新增配置

```diff
+ "dropout": 0.1,        # 已有，确保实际使用
+ "warmup_steps": 4000,   # 预热步数
+ "label_smoothing": 0.1, # 标签平滑
+ "beam_size": 5,         # 束搜索宽度
+ "seed": 42,             # 随机种子
+ "save_best": True,       # 保存最佳模型
+ "patience": 3,          # 早停耐心值
```

### 1.2 `models.py` — 修复 Dropout + 拼写

**改动点：**
1. `LayerNormlization` → `LayerNormalization`
2. `InputEmbedding.__init__` 加 `self.dropout = nn.Dropout(config["dropout"])`
3. `MultiHeadAttention.__init__` 加 `self.attn_dropout = nn.Dropout(config["dropout"])`
4. `FeedForward.__init__` 加 `self.dropout = nn.Dropout(config["dropout"])`
5. `forward` 中应用 dropout

**设计思考：**
- Dropout 放在哪：参照原始 Transformer 论文的位置
  - Embedding 后（`dropout` in paper）
  - Attention softmax 后（`attention_dropout` in paper）
  - FFN 激活函数后（`relu_dropout` in paper）
- Post-LN vs Pre-LN：当前是 Post-LN（原始 paper），保留不做改动

### 1.3 `generate.py` — EOS 中断

- `batch_generate` 中：对每个样本独立追踪是否已生成 EOS，已完成的样本停止扩展
- **注意**：不能简单 break，因为 batch 内各样本长度不同

### 1.4 `train.py` — 随机种子

```python
import random, numpy as np
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
```

---

## Phase 2：训练优化 — 文件改动清单

### 2.1 `scheduler.py`（新文件）

```python
class WarmupScheduler:
    """Transformer 原文的预热 + 平方根倒数衰减"""
    def __init__(self, optimizer, d_model, warmup_steps, factor=1.0):
        ...
    def step(self, step_num):
        ...
```

公式：`lr = factor * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))`

### 2.2 `train.py` — 重构训练循环

**改动点：**
1. 加入 WarmupScheduler
2. 加入 Label Smoothing Loss（替代普通 CrossEntropyLoss）
3. 加入验证集（从训练集切 10% 作为验证集，而非直接用测试集调参）
4. Early Stopping：验证 Loss 连续 patience 轮不降则停止
5. 保存最佳模型（验证 Loss 最低时），而非每 5 轮固定保存
6. 记录更详细的日志（每个 epoch 的 train/val loss + lr）

**为什么不直接用测试集做早停？**
因为测试集应该是 final evaluation 用的，用测试集调参会
导致评估偏差。正确做法：train 切 10% 做 validation，用 val loss
决定早停，最后用 test set 做一次最终评估。

### 2.3 `models.py` — LabelSmoothingLoss（可加在 models.py 或新文件）

```python
class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.1, ignore_index=0):
        ...
    def forward(self, logits, target):
        ...
```

---

## Phase 3：解码升级 — 文件改动清单

### 3.1 `generate.py` — Beam Search

```python
def beam_decode(model, ws, src_ids, max_len, beam_size=5, len_penalty=0.6):
    """
    束搜索解码

    核心逻辑：
    1. 初始序列 [SOS]
    2. 每一步，对当前 beam 的每个候选扩展 vocab，得到 top-k
    3. 选择全局 top beam_size 个（按归一化得分）
    4. EOS 完成的候选移到 finished 列表
    5. 重复直到所有候选都 EOS 或达到 max_len
    6. 得分归一化：score / (len + 1)^len_penalty
    """
```

**设计思考：**
- 长度惩罚指数 0.6~1.0：平衡短回答和长回答
- 最大候选数设为 beam_size * 2，防止所有候选同时 EOS 导致退化
- 如果所有活跃候选都 EOS 了提前终止

### 3.2 `evaluate.py` — 使用 Beam Search 重新评估

---

## Phase 4：评估体系 — 文件改动清单

### 4.1 `requirements_eval.txt`（新文件）

```
nltk>=3.6
rouge-score>=0.1
```

### 4.2 `evaluate.py` — 全面重构

**度量指标：**
1. **Perplexity**：模型对测试集的困惑度（最基本的生成质量指标）
2. **BLEU-1/2/3/4**：n-gram 精确匹配，NLTK 实现
3. **ROUGE-L**：最长公共子序列召回
4. **长度比**：生成长度 / 参考答案长度，分析偏短还是偏长
5. **Token Match**：保留原指标做对比

**Bad Case 分类（关键加分项）：**
对每个生成样本，手动（或启发式）打上标签：
- ✅ Good：语义相关，表达流畅
- ⚠️ Generic：通用/安全回复（如"听起来你很困扰"）
- ❌ Repetition：重复循环
- ❌ Hallucination：答非所问/事实错误
- ❌ Incomplete：句子未完成

统计各类占比，用表格展示。

### 4.3 `diagnose.py`（新文件）— 自动诊断

```python
class GenerationDiagnoser:
    """
    对一批生成结果做自动诊断：
    - 重复率（bigram/trigram 重复占比）
    - 多样性（distinct-1/2）
    - 平均长度 / 长度方差
    - OOV 比例（生成中 UNK 占比）
    """
```

---

## Phase 5：LoRA 微调 — 新文件

### 5.1 `lora_finetune.py`

**设计决策：**
- 基座模型选择：优先选 **Qwen2.5-1.5B**（中文好，显存友好）
  备选：ChatGLM3-1.5B、GPT-2-chinese
- 依赖：`transformers >= 4.37`, `peft`, `datasets`, `accelerate`
- 数据格式：instruction 模板

```
模板：
以下是一个心理咨询对话，请根据用户的问题给出专业的回答。
用户：{问题}
助手：{回答}
```

- 训练参数：
  - LoRA rank=8, alpha=32, target_modules=["q_proj", "v_proj"]
  - lr=2e-4, batch_size=8 (gradient_accumulation=4 等效 bs=32)
  - 5 epoch, fp16
  - 只训练 1 epoch 时保存一次

### 5.2 `lora_infer.py`

加载 adapter 并推理，和 `chat()` 类似的交互接口。

### 5.3 `evaluate_lora.py`

用同一个评估框架（BLEU/ROUGE/Perplexity）评估 LoRA 模型，保证对比公平。

---

## Phase 6：可视化分析 — 新文件

### 6.1 `visualize_attention.py`

- 选择 3~5 个示例问题
- 提取 Encoder 最后一层的 attention weight
- 绘制热力图（输入词 × 输入词）
- 分析：模型是否关注了问题中的关键心理词汇（"焦虑"、"失眠"、"烦躁"）

### 6.2 `visualize_generation.py`

- 同一个问题，用 greedy vs beam=3 vs beam=5 生成
- 对比生成结果的质量差异

---

## Phase 7：报告更新

### 报告改动表

| 章节 | 改动 |
|------|------|
| 4.2 数据集 | 补充数据分布分析（对话长度分布柱状图） |
| 4.4 训练 | 更新损失表 + 加入学习率变化曲线 |
| **4.5 测试** | **全面重写**：多指标表格 + Bad Case 分析 + 解码策略对比 |
| **4.6 消融实验（新增）** | Dropout 有无、Beam size 影响、模型规模对比 |
| 4.7 预训练模型（新增） | LoRA 微调结果 + 与自建模型对比 |
| 4.8 可视化（新增） | Attention 热力图分析 |
| 5 结论 | 加入对比总结 + 更深刻的反思 |

---

## 附录：各阶段预期时间（实际可控）

| Phase | 估计时间 | 文件数 | 关键产出 |
|-------|---------|--------|---------|
| 1 修复 | 30min | 4 | 干净的基线代码 |
| 2 训练优化 | 1.5h + 重训 | 2新 + 1改 | 更好的模型（新 .pt） |
| 3 解码 | 1h | 1改 | Beam Search 实现 |
| 4 评估 | 1.5h | 1新 + 1改 | 全面的评估报告数据 |
| 5 LoRA | 2h + 微调 | 3新 | 对比基线 |
| 6 可视化 | 1h | 2新 | 报告用图 |
| 7 报告 | 2~3h | 1改 | 最终报告 |

**总计**：编码 ~7.5h + 训练等待（可并行） + 报告 ~3h = **约 2~3 天**

---

## 核心原则

1. **先修 bug 再上新功能** — 不能带着 bug 做优化
2. **每个改动可回滚** — 一次改一个文件，改完验证
3. **评估先行** — 没有评估指标，优化就是瞎调
4. **保留所有中间结果** — 方便报告做对比
5. **不自嗨** — 所有分析以报告可用为最终目的
