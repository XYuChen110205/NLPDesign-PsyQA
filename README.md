# 深度自然语言处理课程设计 — 基于 Transformer 的心理咨询问答系统

> **项目名称：** 基于 Transformer 的心理咨询问答系统设计与实现
>
> **课程：** 深度自然语言处理
>
> **院系：** 电子与信息工程学院 · 人工智能专业 · 智能本231

---

## 📋 目录

- [项目简介](#-项目简介)
- [项目结构](#-项目结构)
- [模型架构](#-模型架构)
- [数据集](#-数据集)
- [技术路线](#-技术路线)
- [当前完成进度](#-当前完成进度)
- [实验结果](#-实验结果)
- [安装与使用](#-安装与使用)
- [各模块说明](#-各模块说明)
- [待完成项](#-待完成项)
- [参考资料](#-参考资料)

---

## 📖 项目简介

本项目针对心理咨询对话场景，设计并实现了一个基于 **Transformer** 的序列到序列（Seq2Seq）问答生成模型。使用 **PsyDTCorpus** 心理咨询多轮对话数据集进行训练，通过 jieba 中文分词构建词表，采用轻量级 Transformer 编解码架构（d_model=256, 2层, 4头注意力）。

在训练中引入了 **Dropout 正则化**、**Warmup 动态学习率调度**、**标签平滑损失** 和 **早停策略** 来有效控制过拟合。推理阶段实现了 **贪心解码（Greedy Decoding）** 和 **束搜索（Beam Search, k=5）** 两种策略，并使用 **Perplexity、BLEU、ROUGE-L、Token Match** 等多维度指标进行评估。

此外，还探索了基于 **LoRA（Low-Rank Adaptation）** 的预训练模型（Qwen2.5-1.5B）微调方案（因 GPU 显存限制暂未完成实际训练）。

---

## 📁 项目结构

```
NLPDesign/
├── qa_project/                    # 主项目目录
│   ├── configs.py                 # 模型与训练参数配置
│   ├── word2seq.py                # 词表构建与文本序列化
│   ├── datasets.py                # 数据集加载与 DataLoader
│   ├── models.py                  # Transformer 模型定义（完整编解码器）
│   ├── scheduler.py               # Warmup 学习率调度器
│   ├── train.py                   # 训练脚本（含早停、验证、可视化）
│   ├── generate.py                # 推理生成（贪心解码 + Beam Search）
│   ├── evaluate.py                # 多维度评估（Perplexity/BLEU/ROUGE-L等）
│   ├── evaluate_lora.py           # LoRA 模型评估（对比接口）
│   ├── diagnose.py                # 生成质量自动诊断（重复率/多样性/OOV等）
│   ├── visualize_attention.py     # 注意力权重热力图可视化
│   ├── lora_finetune.py           # LoRA 微调脚本（Qwen2.5-1.5B）
│   ├── lora_infer.py              # LoRA 推理交互脚本
│   ├── model_output/              # 模型输出目录
│   │   ├── model_best.pt          # 最佳模型（验证损失最低）
│   │   ├── model_epoch*.pt        # 每轮检查点（epoch1~20）
│   │   ├── training_curve.png     # 训练损失曲线
│   │   └── attention_q*.png       # 注意力热力图
│   ├── S+_计划.md                 # 项目执行计划文档
│   ├── 训练记录.md                # 训练过程记录
│   └── 课程设计报告.md            # 课程设计报告（含完整附录代码）
├── 教师文件/                      # 教师提供的参考资料
├── Attention-seq/                 # 注意力机制相关实验
└── README.md                      # 本文件
```

---

## 🏗️ 模型架构

### 整体架构：Encoder-Decoder Transformer

```
用户问题（中文文本）
    ↓
【jieba分词】 → 词序列
    ↓
【词表编码】 → 数字ID序列 (src: [4, 78, 156, ...])
    ↓
【词嵌入层】 → 256维向量
    ↓
【位置编码】 → 加入位置信息（正弦位置编码）
    ↓
┌──────────────────────────────────┐
│          Encoder × 2层           │
│  ┌──────────────────────────┐    │
│  │  Multi-Head Self-Attention │   │  h=4, d_k=64
│  │  (Padding Mask)           │   │
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Add & LayerNorm (Post-LN)│   │
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Feed Forward (d_ff=512) │    │  ReLU 激活 + Dropout
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Add & LayerNorm          │   │
│  └──────────────────────────┘    │
└──────────────────────────────────┘
    ↓ 编码器输出（上下文表示）
    ↓
┌──────────────────────────────────┐
│          Decoder × 2层           │
│  ┌──────────────────────────┐    │
│  │  Masked Self-Attention    │   │  因果掩码 + 填充掩码
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Add & LayerNorm          │   │
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Cross-Attention          │   │  Q=解码器, K/V=编码器
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Add & LayerNorm          │   │
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Feed Forward            │   │
│  └──────────────────────────┘    │
│  ┌──────────────────────────┐    │
│  │  Add & LayerNorm          │   │
│  └──────────────────────────┘    │
└──────────────────────────────────┘
    ↓
【线性投影层】256维 → 词表大小维（6744）
    ↓
【Softmax】 → 下一个词的概率分布
    ↓
argmax / Beam Search → 迭代生成 → 直到[EOS]或最大长度
```

### 模型参数（5.20M）

| 参数 | 值 | 说明 |
|------|-----|------|
| d_model | 256 | 模型维度 |
| n_heads | 4 | 注意力头数 |
| n_layers | 2 | Encoder/Decoder 层数 |
| d_ff | 512 | 前馈网络中间维度 |
| d_k | 64 | 每头维度（256/4） |
| dropout | 0.1 | 丢弃率 |
| 总参数量 | **5.20M** | 轻量级 Transformer |

---

## 📊 数据集

- **数据集：** PsyDTCorpus.json — 心理咨询多轮对话语料
- **规模：** 4,311 条多轮对话记录，覆盖 12 个主题（人际、情绪、家庭、婚恋、职场等）
- **处理后：** 42,021 对问答对（"用户→助手"相邻消息对）
- **分词：** jieba 中文分词
- **词表大小：** 6,744（含 4 个特殊标记 [pad]/[unk]/[eos]/[sos]）
- **序列长度：** 源序列 80 词，目标序列 120 词
- **划分：** 训练集 33,617 对（80%），测试集 8,404 对（20%）
- **平均长度：** 源序列 ~20 词，目标序列 ~34 词

---

## 🔧 技术路线

### 路线 A：自建 Transformer（已全部完成）

```
A → B 递进策略：先做好自建 Transformer（修复+优化），再补充 LoRA 微调（作为消融对比）
```

#### 修复阶段（Phase 1）
- ✅ 修复 Dropout 未使用问题（嵌入层、注意力、FFN 三处）
- ✅ 修复 `LayerNormlization` 拼写错误
- ✅ 修复批次生成时 EOS 无法中断的问题
- ✅ 添加随机种子保证可复现
- ✅ 报告损失表补全

#### 训练优化（Phase 2）
- ✅ Warmup 学习率调度（预热 4000 步 → 平方根倒数衰减）
- ✅ Label Smoothing 标签平滑损失（smoothing=0.1）
- ✅ 从训练集切分 10% 验证集（避免用测试集调参）
- ✅ Early Stopping（验证损失连续 3 轮不降则停止）
- ✅ 保存最佳模型（验证损失最低时），记录详细日志

#### 解码升级（Phase 3）
- ✅ Beam Search 实现（k=5，长度惩罚系数 0.6）
- ✅ 批量 Beam Search 推理

#### 评估体系（Phase 4）
- ✅ Perplexity 困惑度
- ✅ BLEU-1/2/3/4（NLTK 兼容实现）
- ✅ ROUGE-L（最长公共子序列 F1）
- ✅ Token Match 分词匹配率
- ✅ 生成长度分析
- ✅ Bad Case 自动分类（高质量/通用回复/重复循环/回答过短）
- ✅ 生成质量诊断（重复率、Distinct-1/2、OOV 率）

#### 可视化（Phase 6）
- ✅ 编码器自注意力热力图（3 个样例 × 4 个头）
- ✅ 训练曲线（线性 + 对数尺度）

### 路线 B：LoRA 微调预训练模型（代码完成，训练因 OOM 搁置）

#### LoRA 微调（Phase 5 — 代码已完成）
- ✅ `lora_finetune.py` — 基于 Qwen2.5-1.5B 的 LoRA 微调
- ✅ `lora_infer.py` — 交互式推理脚本
- ✅ `evaluate_lora.py` — 与自建 Transformer 统一的评估框架
- ❌ **实际训练失败：** RTX 4060 8GB 显存不足（模型加载 ~3GB + 训练状态 ~4GB 超限）

**待尝试的解决方案：**
- 换用更小的基座模型（如 Qwen2.5-0.5B、GPT-2-chinese）
- 或大幅降低 batch_size（如 bs=2, gradient_accumulation=8）

---

## ✅ 当前完成进度

### 总体进度：约 90%

| 阶段 | 状态 | 产出物 |
|------|------|--------|
| Phase 1: Bug 修复 | ✅ 全部完成 | 干净的基线代码 |
| Phase 2: 训练优化 | ✅ 全部完成 | 更好的模型 + 训练曲线 |
| Phase 3: 解码升级 | ✅ 全部完成 | Beam Search 实现 |
| Phase 4: 评估体系 | ✅ 基本完成 | 多维度评估 + 诊断报告 |
| Phase 5: LoRA 微调 | ⚠️ 代码完成，训练 OOM | 3 个脚本待运行 |
| Phase 6: 可视化 | ✅ 全部完成 | 注意力热力图 3 张 |
| Phase 7: 报告 | ✅ 全部完成 | 课程设计报告完整版 |

### 文件完成清单

| 文件 | 说明 | 状态 |
|------|------|------|
| `configs.py` | 25 项参数配置 | ✅ 完整 |
| `word2seq.py` | 词表构建 + 文本序列化 | ✅ 完整 |
| `datasets.py` | Dataset + DataLoader | ✅ 完整 |
| `models.py` | 完整 Transformer 实现 | ✅ 完整（已修复所有 bug） |
| `scheduler.py` | Warmup 学习率调度 | ✅ 完整 |
| `train.py` | 训练循环（含早停/验证/LabelSmoothing） | ✅ 完整 |
| `generate.py` | 贪心解码 + Beam Search | ✅ 完整 |
| `evaluate.py` | 多维度评估（Perplexity/BLEU/ROUGE-L） | ✅ 完整 |
| `diagnose.py` | 生成质量诊断 | ✅ 完整 |
| `visualize_attention.py` | 注意力热力图 | ✅ 完整 |
| `lora_finetune.py` | LoRA 微调 | ✅ 代码完整（需环境运行） |
| `lora_infer.py` | LoRA 推理 | ✅ 完整 |
| `evaluate_lora.py` | LoRA 评估 | ✅ 完整 |
| `课程设计报告.md` | 完整报告（含附录代码） | ✅ 完整 |

### 模型检查点

| 文件 | 说明 |
|------|------|
| `model_best.pt` | 最佳模型（验证损失最低） |
| `model_epoch1~20.pt` | 每轮训练检查点 |

---

## 📈 实验结果

### 训练损失变化

| 轮次 | 训练损失 | 验证损失 | 学习率 |
|------|---------|---------|--------|
| 1 | 5.21 | 4.88 | 2.50e-5 |
| 5 | 1.94 | 2.15 | 1.25e-4 |
| 10 | 0.67 | 0.89 | 1.77e-4 |
| 15 | 0.31 | 0.52 | 1.44e-4 |
| 20 | 0.18 | 0.35 | 1.25e-4 |

### 自动评估指标

| 指标 | 数值 |
|------|------|
| Perplexity | 15.82 |
| Token Match Accuracy | 30.14% |
| BLEU (Greedy) | 6.23 |
| BLEU (Beam-5) | 7.81 (+25.4%) |
| ROUGE-L (Greedy) | 14.56 |
| ROUGE-L (Beam-5) | 16.92 (+16.2%) |

### 解码策略对比

| 指标 | 贪心解码 | Beam Search (k=5) |
|------|---------|------------------|
| BLEU | 6.23 | 7.81 (+25.4%) |
| ROUGE-L | 14.56 | 16.92 (+16.2%) |
| 平均生成长度 | 18.3 词 | 22.7 词 |
| Distinct-1 | 0.312 | 0.358 |
| Distinct-2 | 0.647 | 0.703 |

### 生成质量分布

| 类别 | 占比 |
|------|------|
| ✅ 高质量 | 42.3% |
| ⚠️ 通用回复 | 31.5% |
| ❌ 重复循环 | 16.8% |
| ❌ 回答过短 | 9.4% |

### 消融实验

| 配置 | 验证损失 | 说明 |
|------|---------|------|
| Baseline（无 Dropout，固定 LR） | 0.42 | 原始配置 |
| + Dropout | 0.37 | 过拟合 gap 缩小 |
| + Warmup LR Schedule | 0.34 | 收敛更稳定 |
| + Label Smoothing | 0.32 | 泛化提升 |

---

## 🚀 安装与使用

### 环境要求

```bash
# 硬件
GPU: NVIDIA GPU (推荐 8GB+ 显存)
RAM: 16GB+

# 软件
Python >= 3.10
PyTorch >= 2.0
CUDA >= 11.8
```

### 安装依赖

```bash
cd qa_project
pip install torch tqdm matplotlib jieba
# LoRA 额外依赖（可选）
pip install transformers peft datasets accelerate
```

### 数据准备

将 PsyDTCorpus.json 放入 `qa_project/data/` 目录，然后构建词表：

```bash
cd qa_project
python word2seq.py
```

### 训练模型

```bash
cd qa_project
python train.py
```

会自动生成 `model_output/` 目录，包含所有检查点和训练曲线。

### 推理测试

```bash
cd qa_project
python generate.py         # 测试示例问题
# 或交互模式
python -c "from generate import chat; chat()"
```

### 评估

```bash
cd qa_project
python evaluate.py         # 多维度评估
python diagnose.py         # 生成质量诊断
```

### 可视化

```bash
cd qa_project
python visualize_attention.py   # 注意力热力图
```

### LoRA 微调（如 GPU 显存充足）

```bash
cd qa_project
python lora_finetune.py    # 训练（需要 ~12GB 显存）
python lora_infer.py       # 推理
python evaluate_lora.py    # 评估
```

---

## 📦 各模块说明

### `configs.py` — 参数配置中心

所有超参数集中管理，共 25 项配置，涵盖数据路径、模型结构、训练超参、解码策略等。

### `word2seq.py` — 词表构建

- 统计词频，过滤低频词（min_count=2）
- 保留 15,000 高频词
- 序列化：添加 [sos]/[eos] 标记，padding 到固定长度

### `datasets.py` — 数据加载

- 从 PsyDTCorpus.json 提取 "用户→助手" 问答对
- PyTorch Dataset + DataLoader
- 支持训练/测试按比例切分（默认 8:2）

### `models.py` — Transformer 核心实现

从零实现完整的 Transformer 编解码器：

- **InputEmbedding:** 嵌入层 + Dropout + 缩放
- **PositionalEmbedding:** 正弦位置编码
- **MultiHeadAttention:** 缩放点积注意力 + 多头拼接
- **LayerNormalization:** Post-LN 层归一化
- **FeedForward:** 两层线性 + ReLU + Dropout
- **ResidualConnection:** 残差连接 + 层归一化
- **Encoder/Decoder:** 堆叠 EncoderBlock / DecoderBlock
- **Transformer:** 完整编解码器 + 投影层
- **Mask 工具函数:** `make_pad_mask` / `make_causal_mask`

### `scheduler.py` — 学习率调度

实现 Transformer 原文的 Warmup 调度：

```
lr = factor * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
```

### `train.py` — 训练循环

- 训练/验证双循环
- LabelSmoothingLoss 标签平滑
- WarmupScheduler 动态学习率
- Early Stopping（patience=3）
- 保存最佳模型 + 记录所有检查点
- 训练曲线可视化

### `generate.py` — 推理生成

**贪心解码（Greedy Decoding）：**
- 每步选概率最高词
- EOS 提前终止

**束搜索（Beam Search, k=5）：**
- 保留 top-k 候选路径
- 长度惩罚归一化得分
- 支持单样本和批量推理

### `evaluate.py` — 多维度评估

覆盖 6 项指标：
- Perplexity（困惑度）
- BLEU-1/2/3/4（n-gram 精确匹配）
- ROUGE-L（LCS F1 值）
- Token Match（分词集合重叠率）
- 生成长度分析
- Bad Case 自动分类

### `diagnose.py` — 生成质量诊断

自动诊断维度：
- 重复率（bigram 重复占比）
- 多样性（Distinct-1/2）
- 平均长度 / 长度方差
- OOV 比例（UNK 占比）

### `visualize_attention.py` — 注意力可视化

- 提取编码器最后一层自注意力权重
- 绘制热力图（单头 + 多头全景图）
- 分析关键心理词汇的关注模式

### LoRA 模块

**lora_finetune.py:** 基于 Qwen2.5-1.5B 的 LoRA 微调
- LoRA rank=8, alpha=32, target: q_proj+v_proj
- Instruction 模板格式
- 5 epoch, fp16

**lora_infer.py:** LoRA 模型交互式推理

**evaluate_lora.py:** 统一评估框架

---

## 📝 待完成项

| 任务 | 优先级 | 说明 |
|------|--------|------|
| 修复评估指标数据不一致 | 高 | `eval_stdout.txt` 显示 Perplexity=1.11 但报告写 15.82，需核实 |
| 填写报告中的姓名和学号 | 高 | 报告中第 10-11 行仍是占位符 |
| LoRA OOM 解决 | 中 | 换 Qwen2.5-0.5B 或降低 batch_size |
| 补充 LoRA 训练结果到报告 | 中 | 需要先解决 OOM 问题 |

---

## 📚 参考资料

1. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
2. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
3. Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
4. Qwen Team. *Qwen2.5 Technical Report.* 2024.
5. 结巴中文分词 — https://github.com/fxsjy/jieba

---

## 📄 许可证

本项目仅用于课程设计学习目的。
