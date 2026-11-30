# Chinese Text Fraud Detection

中文文本诈骗风险二分类项目。给定一段文本，模型预测其属于正常文本（0）或疑似诈骗文本（1）。项目在相同的数据划分上提供两种训练方案：中文 RoBERTa 微调，以及基于字符 n-gram 的逻辑回归。

## Methodology

数据准备阶段去除文本首尾空白，过滤空文本和未知标签，将 `white`、`black` 分别映射为 0、1。划分以 `f_index` 为单位，用固定种子打乱分组后，默认按 80% / 10% / 10% 分配至训练、验证和测试集。同组样本进入同一子集，降低关联文本跨集合造成的数据泄漏风险。缺失分组标识的记录按单条样本处理。

RoBERTa 使用 PyTorch 和 Hugging Face Transformers 微调二分类模型，每轮结束后按验证集 F1 选择最佳检查点，再在测试集上评估。对照模型仅在训练集拟合字符级 TF-IDF（1 至 3 元字符片段）和 Logistic Regression。两种方法均报告 Accuracy、Precision、Recall 和 F1。

预训练模型采用 HFL 发布的中文全词掩码模型，上游模型卡标注 Apache-2.0 许可。模型与方法详见 [hfl/chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext) 和 [Cui et al., Findings of EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.58/)。

## Repository Structure

| 入口 | 用途 |
| --- | --- |
| `prepare_dataset.py` · `prepare_demo_data.py` | 分别用于原始数据分组划分、合成示例生成 |
| `train_roberta.py` · `train_tfidf_lr.py` | 训练两类模型并保存评估结果 |
| `predict_roberta.py` | 用微调后的检查点执行单条或批量推理 |
| `utils.py` | 共用的数据读取、随机种子和指标计算 |
| `scripts/` | 两种模型的 Bash 演示入口 |

## Dataset & Evaluation

已有实验记录包含 80,000 条有效文本，分属 40,000 个组。下表为样本数量，每个子集的两个类别各占一半。[划分记录](split_summary.json)

| 子集 | 正常 | 疑似诈骗 | 合计 |
| --- | ---: | ---: | ---: |
| 训练 | 32,000 | 32,000 | 64,000 |
| 验证 | 4,000 | 4,000 | 8,000 |
| 测试 | 4,000 | 4,000 | 8,000 |

原始语料的公开分发许可尚未确认。复现实验流程可使用自行取得授权的语料。合成 Demo 使用独立的 60 条示例，按样本打乱后生成 42 / 9 / 9 条训练、验证和测试记录，用于检查训练与推理流程。

## Installation & Usage

在项目根目录使用 Python 3.10 或 3.11 安装依赖。以下 Bash 脚本分别生成 `data/synthetic/` 下的演示数据并运行对应模型。

```bash
python -m pip install -r requirements.txt
bash scripts/run_tfidf_demo.sh
bash scripts/run_roberta_demo.sh
```

使用自己的数据时，将 UTF-8 JSON 数组保存到 `data/raw/total.json`，或通过 `--input_file` 指向 JSONL 文件。每条记录包含文本、标签和可选分组标识，例如 `{"text":"明天下午三点开会。","label_binary":"white","f_index":"meeting-01"}`。以下命令先生成 `data/processed/` 下的三个 JSONL 文件，再训练模型。RoBERTa 默认从 Hugging Face 加载预训练模型，离线训练可用 `--model_name_or_path` 指定含配置、分词器及权重的完整本地目录。

```bash
python prepare_dataset.py --input_file data/raw/total.json --output_dir data/processed
python train_roberta.py --data_dir data/processed --output_dir outputs/roberta
python train_tfidf_lr.py --train_file data/processed/train.jsonl --val_file data/processed/val.jsonl --test_file data/processed/test.jsonl --output_dir outputs/tfidf_lr
```

RoBERTa 将最佳检查点保存到输出目录的 `best_model/`，测试指标写入 `test_metrics.json`。批量推理支持带 `text` 字段的 JSONL 或 CSV，输出 JSONL 包含原文、预测标签、类别名称和两个类别的概率。

```bash
python predict_roberta.py --model_dir outputs/roberta/best_model --text "请把明天的会议时间发给我。"
python predict_roberta.py --model_dir outputs/roberta/best_model --input_file data/processed/test.jsonl --output_file outputs/roberta/predictions.jsonl
```
