# Transformer 实现

本项目实现了基于论文《Attention Is All You Need》的Transformer模型，包括multi-head self-attention、position-wise FFN、残差连接+LayerNorm、位置编码等核心组件。

## 项目结构

```
.
├── src/
│   ├── transformer/
│   │   ├── __init__.py
│   │   ├── attention.py      # 注意力机制实现
│   │   ├── layers.py         # 基础层实现
│   │   ├── encoder.py        # 编码器实现
│   │   ├── decoder.py        # 解码器实现
│   │   └── transformer.py    # Transformer模型实现
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_utils.py     # 数据处理工具
│   │   ├── train_utils.py    # 训练工具
│   │   └── visualization.py  # 可视化工具
│   ├── __init__.py
│   └── train.py              # 训练脚本
├── scripts/
│   └── run.sh                # 运行脚本
├── data/                     # 数据集目录
│   └── de-en/                # 德语-英语数据集
├── results/                  # 训练结果保存目录
├── requirements.txt          # 依赖包
└── README.md                 # 项目说明
```

## 环境要求

- Python 3.8+
- PyTorch 1.8+
- CUDA 11.0+ (如果使用GPU)

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据集

### 玩具数据集

项目默认使用随机生成的玩具数据集进行模型验证，无需额外下载。

### IWSLT2017 数据集

本项目支持使用 IWSLT2017 (EN↔DE) 数据集进行训练，包括英语到德语和德语到英语的翻译任务。

#### 数据集结构

IWSLT2017 数据集应放置在 `data` 目录下，结构如下：

```
data/
└── de-en/
    ├── train.tags.de-en.de   # 德语训练数据
    ├── train.tags.de-en.en   # 英语训练数据
    ├── IWSLT17.TED.dev2010.de-en.de.xml  # 德语验证数据
    ├── IWSLT17.TED.dev2010.de-en.en.xml  # 英语验证数据
    ├── IWSLT17.TED.tst2010.de-en.de.xml  # 德语测试数据
    └── IWSLT17.TED.tst2010.de-en.en.xml  # 英语测试数据
```

## 运行命令

### 基础训练（小数据集验证）

```bash
bash scripts/run.sh
```

或者直接运行：

```bash
python src/train.py \
    --dataset toy \
    --n_samples 1000 \
    --vocab_size 1000 \
    --max_len 20 \
    --batch_size 64 \
    --d_model 128 \
    --n_layers 2 \
    --n_heads 8 \
    --d_ff 512 \
    --dropout 0.1 \
    --epochs 20 \
    --lr 0.0005 \
    --seed 42
```

### 进阶训练（包含学习率调度、梯度裁剪、AdamW等）

```bash
python src/train.py \
    --dataset toy \
    --n_samples 1000 \
    --vocab_size 1000 \
    --max_len 20 \
    --batch_size 64 \
    --d_model 128 \
    --n_layers 2 \
    --n_heads 8 \
    --d_ff 512 \
    --dropout 0.1 \
    --epochs 30 \
    --lr 0.001 \
    --label_smoothing 0.1 \
    --clip_grad 1.0 \
    --use_adamw \
    --scheduler cosine \
    --patience 5 \
    --seed 42
```

### IWSLT2017 数据集训练（德语到英语）

```bash
python src/train.py \
    --dataset iwslt \
    --data_dir "e:/研究生/研究生课程/大模型应用/Transformer/data" \
    --language_pair de-en \
    --max_len 100 \
    --batch_size 64 \
    --d_model 256 \
    --n_layers 3 \
    --n_heads 8 \
    --d_ff 1024 \
    --dropout 0.1 \
    --epochs 20 \
    --lr 0.0005 \
    --label_smoothing 0.1 \
    --clip_grad 1.0 \
    --use_adamw \
    --scheduler cosine \
    --patience 3 \
    --seed 42
```

### IWSLT2017 数据集训练（英语到德语）

```bash
python src/train.py \
    --dataset iwslt \
    --data_dir "e:/研究生/研究生课程/大模型应用/Transformer/data" \
    --language_pair en-de \
    --max_len 100 \
    --batch_size 64 \
    --d_model 256 \
    --n_layers 3 \
    --n_heads 8 \
    --d_ff 1024 \
    --dropout 0.1 \
    --epochs 20 \
    --lr 0.0005 \
    --label_smoothing 0.1 \
    --clip_grad 1.0 \
    --use_adamw \
    --scheduler cosine \
    --patience 3 \
    --seed 42
```

## 硬件要求

- CPU: 任何现代多核处理器
- RAM: 至少8GB
- GPU: 推荐使用NVIDIA GPU (至少4GB显存)，但小数据集验证也可在CPU上运行

## 功能特点

1. **基础功能**：
   - 完整实现Transformer架构
   - 在小数据集上训练并验证loss下降

2. **进阶功能**：
   - 学习率调度（cosine、linear、step、plateau）
   - 梯度裁剪
   - AdamW优化器
   - 标签平滑
   - 早停机制
   - 参数数量统计

3. **可视化**：
   - 训练曲线绘制
   - 训练统计数据保存

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)