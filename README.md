# ULTRA-SQE

[![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.4-3C2179)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Quality checks](https://github.com/MitchellYee/Ultra_SQE/actions/workflows/quality.yml/badge.svg)](https://github.com/MitchellYee/Ultra_SQE/actions/workflows/quality.yml)

将 [UltraQuery](https://arxiv.org/abs/2404.07198) 的零样本知识图谱推理能力应用到 SQE 格式的复杂逻辑查询数据。项目使用预训练的 `ultraquery.pth`，在 FB15k、FB15k-237 和 NELL 上批量评估自定义 SQE 查询文件，并输出 MRR 与 Hits@K 指标。

## 项目定位

- **ULTRA / UltraQuery**：不依赖目标图谱特定实体和关系词表，可迁移到新知识图谱进行零样本推理。
- **SQE 数据格式**：将复杂查询组织为可序列化结构，便于覆盖大量分布内和分布外查询模式。
- **本仓库**：提供二者之间的数据加载、批量推理和结果汇总流程。

当前评估流程会过滤包含并集 `u` 或否定 `n` 的查询结构，结果文件名中的 `not_u_not_n` 即表示这一范围。代码可读取 58 类 SQE 结构映射，但默认只评估其中不含 `u`、`n` 的结构。

## 环境要求

推荐环境：

- Python 3.9
- PyTorch 2.1.0
- CUDA 11.8（使用 NVIDIA GPU 时）
- PyTorch Geometric 2.4.0

### Conda + pip

```bash
conda create -n ultra-sqe python=3.9 -y
conda activate ultra-sqe

pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install torch-scatter==2.1.2 torch-sparse==0.6.18 \
  torch-cluster==1.6.3 torch-spline-conv==1.2.2 \
  torch-geometric==2.4.0 \
  -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install -r requirements.txt
```

首次运行会编译 `ultra/rspmm` 中的扩展。GPU 环境需要可用的 `nvcc`；如果 CUDA 不在默认路径，请设置 `CUDA_HOME`。

## 准备模型与数据

### 1. 模型检查点

从 [DeepGraphLearning/ULTRA 的 checkpoints](https://github.com/DeepGraphLearning/ULTRA/tree/main/ckpts) 获取 `ultraquery.pth`，建议放在：

```text
ckpts/ultraquery.pth
```

`ckpts/` 已被忽略，不会将大型权重提交到 Git。

### 2. 数据目录

推荐将每个数据集拆分为图数据和查询文件：

```text
data/
├── FB15k-betae/
│   ├── raw/
│   │   ├── id2ent.pkl
│   │   ├── id2rel.pkl
│   │   └── train.txt
│   └── test/
│       └── fb15k_test_sqe_queries_0.json
├── FB15k-237-betae/
│   ├── raw/
│   │   ├── id2ent.pkl
│   │   ├── id2rel.pkl
│   │   └── train.txt
│   └── test/
│       └── fb15k-237_test_sqe_queries_0.json
└── NELL-betae/
    ├── raw/
    │   ├── id2ent.pkl
    │   ├── id2rel.pkl
    │   └── train.txt
    └── test/
        └── nell_test_sqe_queries_0.json
```

为兼容已有实验目录，程序也支持把 `id2ent.pkl`、`id2rel.pkl`、`train.txt` 和查询 JSON 全部放在数据集根目录。测试文件名应包含 `test` 和 `queries`，例如 `fb15k-237_test_sqe_queries_0.json`。

三份主配置默认指向仓库下的 `data/`。如需使用其他位置，只需修改对应 YAML 中的 `dataset.path`；支持绝对路径和相对配置文件的路径。

## 零样本评估

### FB15k-237

```bash
python script/run_SQE.py \
  -c config/FB15k-237_SQE.yaml \
  --epochs 0 \
  --bpe null \
  --gpus [0] \
  --bs 1 \
  --threshold 0.0 \
  --ultra_ckpt null \
  --qe_ckpt ckpts/ultraquery.pth
```

### FB15k

```bash
python script/run_SQE.py \
  -c config/FB15k_SQE.yaml \
  --epochs 0 --bpe null --gpus [0] --bs 1 --threshold 0.0 \
  --ultra_ckpt null --qe_ckpt ckpts/ultraquery.pth
```

### NELL

```bash
python script/run_SQE.py \
  -c config/NELL_SQE.yaml \
  --epochs 0 --bpe null --gpus [0] --bs 1 --threshold 0.0 \
  --ultra_ckpt null --qe_ckpt ckpts/ultraquery.pth
```

CPU 推理可将 `--gpus [0]` 改为 `--gpus null`，但复杂查询通常更适合在 GPU 上运行。`ultraquery.pth` 对应 `--threshold 0.0`；使用普通 ULTRA 链接预测检查点时，应改用 `--ultra_ckpt` 并根据数据集调高阈值。

## 输出

运行结果写入 `output/`：

- `*_detailed.csv`：每个测试文件的指标、耗时和状态
- `*_<dataset>.csv`：同一数据集多个测试文件的汇总指标
- `*.txt`：配置、运行日志和最终结果

核心指标包括 MRR、Hits@1、Hits@3 和 Hits@10。某个查询文件失败时，错误会写入详细结果和日志，其余文件会继续执行。

## 配置说明

| 参数 | 作用 | 零样本推荐值 |
| --- | --- | --- |
| `--epochs` | 训练轮数 | `0` |
| `--bpe` | 每轮 batch 数 | `null` |
| `--gpus` | GPU 编号；CPU 使用 `null` | `[0]` |
| `--bs` | 查询 batch size | `1` 起步 |
| `--threshold` | 推理分数阈值 | UltraQuery 使用 `0.0` |
| `--qe_ckpt` | UltraQuery 检查点 | `ckpts/ultraquery.pth` |
| `--ultra_ckpt` | 普通 ULTRA 检查点 | UltraQuery 模式使用 `null` |

## 项目结构

```text
├── config/              # FB15k、FB15k-237、NELL 推理配置
├── script/run_SQE.py    # SQE 查询批量评估入口
├── ultra/
│   ├── datasets_query.py# SQE 数据加载与结构映射
│   ├── ultraquery.py    # UltraQuery 模型
│   ├── models.py        # ULTRA 模型
│   └── rspmm/           # 稀疏消息传递扩展
└── requirements.txt
```

## 上游项目与引用

本项目建立在 [DeepGraphLearning/ULTRA](https://github.com/DeepGraphLearning/ULTRA) 的 PyG 实现之上。使用本仓库进行研究时，请引用相应原论文：

```bibtex
@inproceedings{galkin2023ultra,
  title     = {Towards Foundation Models for Knowledge Graph Reasoning},
  author    = {Mikhail Galkin and Xinyu Yuan and Hesham Mostafa and Jian Tang and Zhaocheng Zhu},
  booktitle = {The Twelfth International Conference on Learning Representations},
  year      = {2024}
}

@inproceedings{galkin2024ultraquery,
  title     = {A Foundation Model for Zero-shot Logical Query Reasoning},
  author    = {Mikhail Galkin and Jincheng Zhou and Bruno Ribeiro and Jian Tang and Zhaocheng Zhu},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}
```

## 许可

本仓库沿用上游实现的 [MIT License](LICENSE)，并保留原始版权声明。
