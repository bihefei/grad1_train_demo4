# Demo4 · 大模型上下文学习的命名实体识别（ICL-NER）

## 项目简介

使用**DeepSeek-V3**和**Qwen2.5-72B**对生物医学英文句子做命名实体识别。对比0-shot、1-shot、3-shot三种提示方案。模型通过API推理，无需本地训练或加载权重。

模型返回JSON实体列表。保存的预测记录包含原文`text`、预测实体`entities`和标准答案`gold`。每个实体包含`entity`与`type`。

## 数据集

- 使用**BC5CDR**数据集，识别Chemical（化学品）和Disease（疾病）。数据集来源：[BigBio BC5CDR](https://huggingface.co/datasets/bigbio/bc5cdr)。
- 各组均评估完整测试集**4797 条**，共**9236 个**标注实体（Chemical 4960、Disease 4276）。
- 1-shot和3-shot的示例为从训练集人工挑选的固定样例，直接写在提示词中。0-shot仅给出任务说明和输出格式。

## 项目文件说明

| 文件名 | 作用说明 |
| :--- | :--- |
| `main.py` | 实验入口，调用模型并保存预测和评估结果 |
| `src/data_loader.py` | 读取数据集 |
| `src/prompt_builder.py` | 构造任务指令和少样本提示 |
| `src/llm_client.py` | 封装API调用和重试 |
| `src/parser.py` | 解析模型回包并用json_repair修复异常 JSON |
| `src/evaluator.py` | 计算整体和分类别的Precision、Recall、F1 |
| `src/config_utils.py` | 加载实验配置并支持命令行参数覆盖 |
| `configs/` | 保存模型、Prompt策略和评估设置 |
| `data/bc5cdr/` | 保存train、dev、test三个数据文件|
| `requirements.txt` | 项目依赖清单 |
| `results/` | 按实验保存预测、模型回包和指标 |

## 环境安装

在项目目录运行以下命令。运行新推理前，将`.env.example` 复制为 `.env`，填写 `OPENROUTER_API_KEY`。

```bash
python -m pip install -r requirements.txt
```

## 使用方法

以下命令将新预测写入各自的结果目录。中断后，用相同配置和相同结果目录重跑可继续处理剩余样本。

```bash
python main.py --config configs/zeroshot_deepseek.json
python main.py --config configs/fewshot1_deepseek.json
python main.py --config configs/fewshot3_deepseek.json
python main.py --config configs/zeroshot_qwen.json
python main.py --config configs/fewshot1_qwen.json
python main.py --config configs/fewshot3_qwen.json
```


## 实验结果

（实验改用完整测试集与固定示例后需重新运行，下表数字待重跑后更新。）

| 模型 | Prompt | Precision | Recall | Micro F1 | Chemical F1 | Disease F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3 | 0-shot | 待更新 | 待更新 | 待更新 | 待更新 | 待更新 |
| DeepSeek-V3 | 1-shot | 待更新 | 待更新 | 待更新 | 待更新 | 待更新 |
| DeepSeek-V3 | 3-shot | 待更新 | 待更新 | 待更新 | 待更新 | 待更新 |
| Qwen2.5-72B | 0-shot | 待更新 | 待更新 | 待更新 | 待更新 | 待更新 |
| Qwen2.5-72B | 1-shot | 待更新 | 待更新 | 待更新 | 待更新 | 待更新 |
| Qwen2.5-72B | 3-shot | 待更新 | 待更新 | 待更新 | 待更新 | 待更新 |

各组温度均为0。

## 查看结果

每组目录包含 `metrics.json`（汇总指标）、`predictions.jsonl`（逐条预测）、`raw_responses.jsonl`（模型原始回包）、`config.json`（实验配置）和 `checkpoint.jsonl`（断点记录）。`test_result.txt` 汇总每组的 P/R/F1。

实验运行完成后，可通过以下命令查看结果：

```bash
# 在项目根目录运行
cat results/{zeroshot,fewshot1,fewshot3}_deepseek/metrics.json
cat results/{zeroshot,fewshot1,fewshot3}_qwen/metrics.json
head -n 10 results/fewshot3_deepseek/predictions.jsonl
```
