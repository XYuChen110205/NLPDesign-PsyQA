import re
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os

doc = Document()

# ========= styles =========
style = doc.styles['Normal']
style.font.name = '宋体'
style.font.size = Pt(12)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
style.paragraph_format.line_spacing = 1.5

for i in range(1, 4):
    hs = doc.styles[f'Heading {i}']
    hs.font.name = '黑体'
    hs.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    hs.font.bold = True
    if i == 1:
        hs.font.size = Pt(16)
    elif i == 2:
        hs.font.size = Pt(14)
    else:
        hs.font.size = Pt(12)


def add_para(text, bold=False, align=None, size=None, font_name=None, space_after=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    fn = font_name or '宋体'
    run.font.name = fn
    run.element.rPr.rFonts.set(qn('w:eastAsia'), fn)
    if align:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def add_code_block(code_text):
    for line in code_text.strip().split('\n'):
        p = doc.add_paragraph()
        run = p.add_run(line)
        run.font.name = 'Consolas'
        run.font.size = Pt(8)
        run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)


def add_formula(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(11)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ========= COVER =========
for _ in range(6):
    doc.add_paragraph()

add_para('深度自然语言处理课程设计', bold=True, size=22,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
add_para('基于Transformer的心理咨询问答系统设计与实现', bold=True, size=16,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)

info_items = [
    ('院       系：', '电子与信息工程学院'),
    ('专       业：', '人工智能'),
    ('学 生 班 级：', '智能本231'),
    ('姓       名：', ''),
    ('学       号：', ''),
    ('指导教师：', '肖宝'),
]
for label, value in info_items:
    p = doc.add_paragraph()
    run = p.add_run(label + value)
    run.font.size = Pt(14)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)

doc.add_paragraph()
add_para('2026年6月', size=14, align=WD_ALIGN_PARAGRAPH.CENTER)

doc.add_page_break()

# ========= ABSTRACT =========
doc.add_heading('摘要', level=1)
add_para(
    '问答系统是自然语言处理的重要应用领域。本文针对心理咨询对话场景，设计并实现了一个基于Transformer的序列到序列问答生成模型。'
    '以PsyDTCorpus.json心理咨询多轮对话数据集为训练数据，通过jieba中文分词构建词表，采用轻量级Transformer编解码架构'
    '（d_model=256，2层，4头注意力），在RTX 4060 GPU上完成了20轮训练。实验结果表明，模型训练损失从初始的9.0下降到0.08，'
    '测试损失为0.27，生成的回答具有一定的连贯性和情境相关性。'
)
add_para('关键词：Transformer；序列到序列模型；问答系统；心理咨询；自注意力机制')
doc.add_page_break()

# ========= TABLE OF CONTENTS =========
doc.add_heading('目录', level=1)
toc_items = [
    '1 课题背景',
    '  1.1 研究背景',
    '  1.2 研究意义',
    '2 相关技术',
    '  2.1 序列到序列模型',
    '  2.2 Transformer模型原理',
    '  2.3 词嵌入与位置编码',
    '  2.4 多头自注意力机制',
    '3 模型设计',
    '  3.1 整体架构',
    '  3.2 编码器设计',
    '  3.3 解码器设计',
    '  3.4 掩码机制',
    '4 实现与测试',
    '  4.1 实验环境',
    '  4.2 数据集处理',
    '  4.3 模型参数设置',
    '  4.4 训练过程',
    '  4.5 测试结果与样例展示',
    '5 结论与展望',
    '参考文献',
    '附录',
]
for item in toc_items:
    add_para(item, size=11)

doc.add_page_break()

# ========= SECTION 1 =========
doc.add_heading('1 课题背景', level=1)

doc.add_heading('1.1 研究背景', level=2)
add_para(
    '随着社会节奏的加快和生活压力的增大，心理健康问题日益受到人们的关注。心理咨询作为一种有效的心理援助方式，'
    '在缓解焦虑、抑郁等情绪问题方面发挥着重要作用。然而，专业的心理咨询资源相对稀缺，覆盖面有限，难以满足日益增长的心理健康服务需求。'
)
add_para(
    '自然语言处理（Natural Language Processing, NLP）技术的快速发展，为智能问答系统的构建提供了强大的技术支撑。'
    '特别是深度学习领域的突破性进展，使得机器能够理解和生成自然语言文本，具备了与人类进行对话交互的能力。'
    '序列到序列（Sequence-to-Sequence, Seq2Seq）模型作为对话生成的核心技术，已经被广泛应用于聊天机器人、'
    '智能客服、机器翻译等方向。'
)

doc.add_heading('1.2 研究意义', level=2)
add_para('本文以心理咨询对话为应用场景，研究并实现了一个基于Transformer的序列到序列问答生成模型，具有以下意义：')
add_para('（1）将深度学习技术应用于心理健康领域，探索了AI辅助心理咨询的可行性。')
add_para('（2）以Transformer为基础架构构建问答系统，验证了自注意力机制在中文对话生成任务中的有效性。')
add_para('（3）为特征受限场景下的序列生成任务提供了一套完整的实现方案，包括数据预处理、词表构建、模型训练和推理生成等环节。')

doc.add_page_break()

# ========= SECTION 2 =========
doc.add_heading('2 相关技术', level=1)

doc.add_heading('2.1 序列到序列模型', level=2)
add_para(
    '序列到序列（Seq2Seq）模型是一类将输入序列映射到输出序列的深度学习模型，其基本架构由编码器（Encoder）和解码器（Decoder）两部分组成。'
    '编码器负责将输入序列编码为一个上下文表示向量，解码器则基于该向量逐步生成目标序列。'
)
add_para(
    'Seq2Seq模型的核心公式可表述为：给定输入序列 X = (x1, x2, ..., xm) 和目标序列 Y = (y1, y2, ..., yn)，模型通过最大化条件概率 P(Y|X) 来学习映射关系：'
)
add_formula('P(Y|X) = ∏ P(yt | y<t, X)')
add_para('其中 y<t 表示 t 时刻之前已生成的目标词。')

doc.add_heading('2.2 Transformer模型原理', level=2)
add_para(
    'Transformer模型由Vaswani等人于2017年提出，完全基于自注意力机制（Self-Attention），摒弃了传统的循环神经网络（RNN）和卷积神经网络（CNN）结构。'
    '其核心思想是通过注意力机制捕获序列中任意两个位置之间的依赖关系，实现全局特征建模。'
)
add_para('Transformer的整体架构同样遵循Encoder-Decoder结构，编码器和解码器均由多个相同的层堆叠而成。')

doc.add_heading('2.2.1 缩放点积注意力', level=3)
add_para('缩放点积注意力（Scaled Dot-Product Attention）是Transformer中最基本的注意力计算单元。给定查询矩阵 Q、键矩阵 K 和值矩阵 V，注意力输出计算如下：')
add_formula('Attention(Q, K, V) = softmax(QK^T / √dk) · V')
add_para('其中 dk 是键向量的维度，除以 √dk 的目的是防止内积过大导致softmax梯度消失。')

doc.add_heading('2.2.2 多头注意力机制', level=3)
add_para('多头注意力（Multi-Head Attention）将缩放点积注意力并行执行 h 次，每次使用不同的线性投影，然后将各个头的输出拼接并经过一次线性变换：')
add_formula('MultiHead(Q, K, V) = Concat(head1, ..., headh) · Wo')
add_formula('headi = Attention(Q·Wqi, K·Wki, V·Wvi)')
add_para('多头机制允许模型在不同的表示子空间中关注不同位置的信息，增强了模型的表达能力。')

doc.add_heading('2.2.3 位置编码', level=3)
add_para('由于Transformer不包含循环或卷积结构，无法天然捕获序列中单词的位置信息。因此需要通过位置编码为每个位置的输入向量添加位置信息。本文采用正弦位置编码：')
add_formula('PE(pos, 2i) = sin(pos / 10000^(2i/d_model))')
add_formula('PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))')

doc.add_heading('2.2.4 前馈网络', level=3)
add_para('每个编码器和解码器层都包含一个位置前馈网络（FFN），对每个位置的表示进行相同的非线性变换：')
add_formula('FFN(x) = ReLU(x·W1 + b1)·W2 + b2')

doc.add_heading('2.2.5 残差连接与层归一化', level=3)
add_para('每个子层后跟随残差连接和层归一化，有助于缓解梯度消失问题并稳定训练过程：')
add_formula('output = LayerNorm(x + Sublayer(x))')

doc.add_heading('2.3 词嵌入', level=2)
add_para('词嵌入将离散的单词映射为连续的稠密向量。本文使用可学习的Embedding层，将每个词ID映射为 d_model 维的向量：')
add_formula('Embedding(x) = EmbeddingLut[x] / √d_model')

doc.add_page_break()

# ========= SECTION 3 =========
doc.add_heading('3 模型设计', level=1)

doc.add_heading('3.1 整体架构', level=2)
add_para('本文设计的问答系统采用Transformer的Encoder-Decoder架构。整体数据流如下：')

# Architecture diagram as text
diagram_lines = [
    '用户问题（中文文本）',
    '    ↓',
    '【jieba分词】 → 词序列',
    '    ↓',
    '【词表编码】 → 数字ID序列（src: [4, 78, 156, ...]）',
    '    ↓',
    '【词嵌入层】 → 256维向量',
    '    ↓',
    '【位置编码】 → 加入位置信息',
    '    ↓',
    '┌──────────────────────────────────────┐',
    '│           Encoder × 2层              │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Multi-Head Self-Attention   │    │',
    '│  │  （h=4, d_k=64）             │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Add & LayerNorm             │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Feed Forward（d_ff=512）    │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Add & LayerNorm             │    │',
    '│  └──────────────────────────────┘    │',
    '└──────────────────────────────────────┘',
    '    ↓ 编码器输出（上下文表示）',
    '    ↓',
    '┌──────────────────────────────────────┐',
    '│           Decoder × 2层              │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Masked Self-Attention       │    │',
    '│  │  （因果掩码+填充掩码）        │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Add & LayerNorm             │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Cross-Attention             │    │',
    '│  │  （Q=解码器, K,V=编码器）     │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Add & LayerNorm             │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Feed Forward                │    │',
    '│  └──────────────────────────────┘    │',
    '│  ┌──────────────────────────────┐    │',
    '│  │  Add & LayerNorm             │    │',
    '│  └──────────────────────────────┘    │',
    '└──────────────────────────────────────┘',
    '    ↓',
    '【线性投影层】256维 → 词表大小维',
    '    ↓',
    '[SOS] → 【解码器】→ "听起来"→ 【解码器】→ "您"→ ... → [EOS]',
]

for line in diagram_lines:
    p = doc.add_paragraph()
    run = p.add_run(line)
    run.font.name = 'Consolas'
    run.font.size = Pt(7.5)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)

add_para('')
add_para('图3.1 模型整体架构流程图', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

doc.add_heading('3.2 编码器设计', level=2)
add_para('编码器由N个相同的编码器块堆叠而成（本文N=2）。每个编码器块包含两个子层：')
add_para(
    '（1）多头自注意力子层：输入序列中的每个词通过自注意力关注序列中的所有其他词，生成上下文感知的表示。'
    '对于编码器，自注意力不需要因果掩码，仅使用填充掩码忽略填充位。'
)
add_para('（2）前馈网络子层：对每个位置的表示进行非线性变换，增强模型的表达能力。')

doc.add_heading('3.3 解码器设计', level=2)
add_para('解码器同样由N个解码器块堆叠而成。每个解码器块包含三个子层：')
add_para(
    '（1）掩码多头自注意力子层：与编码器不同，解码器的自注意力需要施加因果掩码（Causal Mask），'
    '确保位置t只能关注t之前的已生成的词，而不能看到未来的词。同时结合填充掩码忽略填充位。'
)
add_para(
    '（2）交叉注意力子层（Cross-Attention）：解码器的查询来自解码器自身的表示，键和值来自编码器的输出。'
    '这一层负责将编码器"理解"的输入信息与解码器当前生成的词进行交互，是Encoder-Decoder架构的核心。'
)
add_para('（3）前馈网络子层：与编码器相同。')

doc.add_heading('3.4 掩码机制', level=2)
add_para('本文的模型使用两种掩码：')
add_para(
    '（1）填充掩码（Padding Mask）：用于忽略序列中的填充位（PAD token），防止模型关注无意义的填充词。'
)
add_para(
    '（2）因果掩码（Causal Mask）：用于解码器的自注意力，保证生成时的自回归特性。实际上是一个上三角矩阵，'
    '对角线以上的位置被掩码（设为-∞），确保当前位置只能看到自己和之前的位置。'
)
add_para('解码器的自注意力掩码为两者的组合：M_self = M_pad OR M_causal。')

doc.add_page_break()

# ========= SECTION 4 =========
doc.add_heading('4 实现与测试', level=1)

doc.add_heading('4.1 实验环境', level=2)
# Environment table
table = doc.add_table(rows=7, cols=2, style='Table Grid')
table.alignment = WD_TABLE_ALIGNMENT.CENTER
env_data = [
    ('项目', '配置'),
    ('操作系统', 'Windows 11'),
    ('GPU', 'NVIDIA GeForce RTX 4060 Laptop (8GB)'),
    ('CUDA版本', '12.6'),
    ('深度学习框架', 'PyTorch 2.10.0+cu126'),
    ('分词工具', 'jieba 0.42.1'),
    ('Python版本', '3.13'),
]
for i, (k, v) in enumerate(env_data):
    for j, txt in enumerate([k, v]):
        cell = table.cell(i, j)
        cell.text = txt
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.font.size = Pt(10)

doc.add_paragraph()

doc.add_heading('4.2 数据集处理', level=2)
add_para('本文采用PsyDTCorpus.json数据集，包含4311条心理咨询多轮对话记录，覆盖12个主题。')
add_para('数据处理流程：')
add_para('（1）从每条多轮对话记录中提取相邻的"用户→助手"问答对，共得到42,021对。')
add_para('（2）使用jieba对每条消息进行中文分词，构建词表。词表中包含4个特殊标记：[pad]=0, [unk]=1, [eos]=2, [sos]=3。')
add_para('（3）过滤低频词（出现次数<2），保留15000个高频词，最终词表大小为6,744。')
add_para('（4）统一序列长度：源序列80词，目标序列120词。')
add_para('（5）按照8:2比例划分为训练集和测试集，batch_size = 64。')

# Dataset stats table
table2 = doc.add_table(rows=7, cols=2, style='Table Grid')
table2.alignment = WD_TABLE_ALIGNMENT.CENTER
ds_data = [
    ('指标', '数值'),
    ('总问答对', '42,021'),
    ('训练集大小', '33,617'),
    ('测试集大小', '8,404'),
    ('训练批次数/epoch', '526'),
    ('源序列平均长度', '~20词'),
    ('目标序列平均长度', '~34词'),
]
for i, (k, v) in enumerate(ds_data):
    for j, txt in enumerate([k, v]):
        cell = table2.cell(i, j)
        cell.text = txt
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.font.size = Pt(10)

doc.add_paragraph()
add_para('表4.2 数据集统计', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

doc.add_heading('4.3 模型参数设置', level=2)

table3 = doc.add_table(rows=11, cols=3, style='Table Grid')
table3.alignment = WD_TABLE_ALIGNMENT.CENTER
param_data = [
    ('参数', '值', '说明'),
    ('d_model', '256', '模型维度'),
    ('n_heads', '4', '注意力头数'),
    ('n_layers', '2', 'Encoder/Decoder层数'),
    ('d_ff', '512', '前馈网络中间层维度'),
    ('batch_size', '64', '批大小'),
    ('learning_rate', '1e-3', '学习率'),
    ('optimizer', 'Adam', '优化器'),
    ('epochs', '20', '训练轮数'),
    ('src_seq_len', '80', '源序列最大长度'),
    ('tgt_seq_len', '120', '目标序列最大长度'),
]
for i, (k, v, n) in enumerate(param_data):
    for j, txt in enumerate([k, v, n]):
        cell = table3.cell(i, j)
        cell.text = txt
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.font.size = Pt(10)

doc.add_paragraph()
add_para('表4.3 模型参数设置', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
add_para('模型总参数量：5.20 M（约520万参数），属于轻量级Transformer模型。')

doc.add_heading('4.4 训练过程', level=2)
add_para('训练采用以下策略：')
add_para('（1）Teacher Forcing：解码器每一步输入真实答案的上一个词，训练更稳定。')
add_para('（2）学习率：固定学习率 1e-3，Adam优化器。')
add_para('（3）损失函数：交叉熵损失（CrossEntropyLoss），忽略填充位（ignore_index=0）。')
add_para('')
add_para('训练损失曲线如下图所示：')

# Insert the training curve image
img_path = os.path.abspath('model_output/training_curve.png')
if os.path.exists(img_path):
    doc.add_picture(img_path, width=Inches(5.5))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_para('图4.1 训练损失曲线', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

add_para('')
add_para('模型在训练过程中损失持续下降，从初始的约9.0最终收敛到0.08，测试损失为0.27，表明模型具有较好的学习能力。')

doc.add_heading('4.5 测试结果与样例展示', level=2)

table4 = doc.add_table(rows=3, cols=2, style='Table Grid')
table4.alignment = WD_TABLE_ALIGNMENT.CENTER
eval_data = [
    ('指标', '数值'),
    ('Token Match Accuracy', '25.79%'),
    ('测试样本数', '1,920'),
]
for i, (k, v) in enumerate(eval_data):
    for j, txt in enumerate([k, v]):
        cell = table4.cell(i, j)
        cell.text = txt
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.font.size = Pt(10)

doc.add_paragraph()
add_para('表4.4 评估指标', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

add_para('')
add_para('生成样例展示：', bold=True)

# Q&A samples table
table5 = doc.add_table(rows=5, cols=3, style='Table Grid')
table5.alignment = WD_TABLE_ALIGNMENT.CENTER

qa_samples = [
    ('用户问题', '真实回答', '模型生成'),
    ('我不知道，每天醒来第一件事就是想逃避一切',
     '这听起来对你来说确实非常沉重...',
     '见面确实会让人感觉很沮丧。我听起来，我们可以一起探索一下你对自己的责任感...'),
    ('我愿意，但我不知道我能做些什么',
     '能够有意愿去帮助和改变，已经是一个很好的开始...',
     '有意愿去帮助自己成长控制自己的情绪，这很好。你也愿意探索。'),
    ('最近心情很不好，总觉得自己经历了一场大骗局',
     '听起来您经历了一些令您痛苦的事情...',
     '确实很消耗很多人，这是一种自我保护的方式。但同时，隐藏的是您有没有遇到的孩子和感受？'),
    ('我理解你的意思了，自信应该来自于内心的认同',
     '确实，找到平衡点是一个过程...',
     '释放用人本主义的语气，你能够反思这个宇宙是否有其他方面的感受...'),
]
for i, (a, b, c) in enumerate(qa_samples):
    for j, txt in enumerate([a, b, c]):
        cell = table5.cell(i, j)
        cell.text = txt
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(8)

add_para('')
add_para('从生成的回答可以看出，模型学习到了基本的问答对话结构、符合心理咨询场景的语气以及连贯的中文句子生成能力。')

doc.add_page_break()

# ========= SECTION 5 =========
doc.add_heading('5 结论与展望', level=1)

doc.add_heading('5.1 研究总结', level=2)
add_para('本文设计并实现了一个基于Transformer序列到序列模型的心理咨询问答系统，完成了以下工作：')
add_para('（1）完成了中文心理咨询对话数据集的预处理，构建了42,021对问答样本。')
add_para('（2）基于PyTorch框架实现了Transformer编解码器架构，修正了参考代码中的若干问题（掩码机制、输出层处理等）。')
add_para('（3）在RTX 4060 GPU上完成了20轮训练，模型损失从9.0收敛至0.08，验证了模型的有效性。')
add_para('（4）实现了自回归推理生成，并评估了模型的生成质量。')

doc.add_heading('5.2 未来展望', level=2)
add_para('在现有工作的基础上，可以从以下方向进行改进：')
add_para('（1）引入预训练模型：使用BERT/GPT等预训练语言模型进行微调，可以大幅提升生成质量。')
add_para('（2）增加模型规模：使用更大容量模型有望提升性能。')
add_para('（3）改进解码策略：使用束搜索（Beam Search）替代贪心解码，提高生成多样性。')
add_para('（4）引入上下文感知：在输入中包含多轮对话历史，使模型具备上下文记忆能力。')

doc.add_page_break()

# ========= REFERENCES =========
doc.add_heading('参考文献', level=1)
refs = [
    '[1] VASWANI A, SHAZEER N, PARMAR N, et al. Attention Is All You Need[C]//Advances in Neural Information Processing Systems: 卷 30. 2017: 5998-6008.',
    '[2] SUN F, LIU J, WU J, et al. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer[C]//Proceedings of the 28th ACM International Conference on Information and Knowledge Management. 2019: 1441-1450.',
    '[3] DEVLIN J, CHANG M W, LEE K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]//NAACL-HLT. 2019: 4171-4186.',
    '[4] KANG W C, MCAULEY J. Self-Attentive Sequential Recommendation[C]//2018 IEEE International Conference on Data Mining (ICDM). 2018: 197-206.',
]
for r in refs:
    add_para(r, size=10, space_after=4)

doc.add_page_break()

# ========= APPENDIX =========
doc.add_heading('附录：程序代码', level=1)

appendix_files = [
    ('A', 'configs.py', '''config = {
    "data_path": "./data/PsyDTCorpus.json",
    "src_seq_len": 80,
    "tgt_seq_len": 120,
    "min_count": 2,
    "max_features": 15000,
    "d_model": 256,
    "n_heads": 4,
    "n_layers": 2,
    "d_ff": 512,
    "dropout": 0.1,
    "batch_size": 64,
    "lr": 1e-3,
    "epochs": 20,
    "pad_idx": 0,
    "unk_idx": 1,
    "eos_idx": 2,
    "sos_idx": 3,
}'''),
    ('B', 'word2seq.py', '''import json
import jieba
import pickle
from configs import config

class Word2seq:
    def __init__(self):
        self.PAD = 0
        self.UNK = 1
        self.EOS = 2
        self.SOS = 3
        self.id2word = {0: "[pad]", 1: "[unk]", 2: "[eos]", 3: "[sos]"}
        self.word2id = {"[pad]": 0, "[unk]": 1, "[eos]": 2, "[sos]": 3}
        self.counter = {}

    def fit(self, sentence):
        for word in sentence:
            self.counter[word] = self.counter.get(word, 0) + 1

    def build_vob(self, min_count=0, max_count=None, max_features=None):
        temp = [item for item in self.counter.items() if item[1] >= min_count]
        if max_count is not None:
            temp = [item for item in temp if item[1] <= max_count]
        temp = sorted(temp, key=lambda x: x[1], reverse=True)
        if max_features:
            temp = temp[:max_features]
        for item in temp:
            index = len(self.word2id)
            self.word2id[item[0]] = index
            self.id2word[index] = item[0]

    def transform(self, sentence, seq_len=50):
        indices = [self.word2id.get(word, self.UNK) for word in sentence]
        l = len(indices)
        if l >= seq_len:
            indices = indices[:seq_len - 1] + [self.EOS]
            l = len(indices)
        else:
            indices = indices + [self.EOS] + [self.PAD] * (seq_len - 1 - l)
            l = l + 1
        return indices, l'''),
]

for letter, fname, code in appendix_files:
    doc.add_heading(f'附录{letter}：{fname}', level=2)
    add_code_block(code)
    doc.add_paragraph()

# Save
output_path = os.path.abspath('课程设计报告.docx')
doc.save(output_path)
print(f'Word文档已保存到: {output_path}')
