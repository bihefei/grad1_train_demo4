import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from src.config_utils import ConfigUtils
from src.data_loader import NERDataLoader
from src.evaluator import StrictEvaluator
from src.llm_client import LLMClient
from src.parser import ResponseParser
from src.prompt_builder import PromptBuilder


def parse_args():
    parser = argparse.ArgumentParser(description="ICL-NER 实验主程序")
    parser.add_argument("--config", required=True, help="实验配置 json 路径")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="覆盖配置里的样本数（调试用小值）")
    parser.add_argument("--temperature", type=float, default=None,
                        help="覆盖配置里的温度")
    parser.add_argument("--num-shots", type=int, default=None,
                        help="覆盖配置里的 few-shot 示例数")
    parser.add_argument("--model", type=str, default=None,
                        help="覆盖配置里的模型名")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--run-dir", help="Fixed result directory for resumable runs")
    return parser.parse_args()


def make_result_dir(experiment_name):
    """按实验名建结果目录；目录已存在则追加时间戳"""
    base = os.path.join("results", experiment_name)
    target = base
    if os.path.exists(target) and os.listdir(target):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = f"{base}_{stamp}"
    os.makedirs(target, exist_ok=True)
    return target


def save_results(result_dir, cfg, records, metrics, raw_responses):
    """把配置、逐条预测、原始输出、汇总指标一起归档"""
    with open(os.path.join(result_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(result_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(result_dir, "raw_responses.jsonl"), "w", encoding="utf-8") as f:
        for rec in raw_responses:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(result_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    overall = metrics["overall"]
    with open("test_result.txt", "a", encoding="utf-8") as f:
        f.write(f"\n===== {cfg['experiment_name']} | "
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        f.write(f"配置: {ConfigUtils.summarize(cfg)}\n")
        f.write(f"Precision: {overall['precision']:.4f}  "
                f"Recall: {overall['recall']:.4f}  F1: {overall['f1']:.4f}\n")
        for etype, m in metrics["per_type"].items():
            f.write(f"  [{etype}] P={m['precision']:.4f} "
                    f"R={m['recall']:.4f} F1={m['f1']:.4f}\n")
        f.write(f"结果目录: {result_dir}\n")


def main():
    args = parse_args()
    cfg = ConfigUtils.override(ConfigUtils.load(args.config), args)

    print("=" * 60)
    print("实验配置:", ConfigUtils.summarize(cfg))
    print("=" * 60)

    # 示例从train、考题从test，互不重叠
    loader = NERDataLoader(cfg["data_dir"], seed=cfg["seed"])
    examples = (loader.sample_few_shots(cfg["num_shots"])
                if cfg["prompt_strategy"] == "fewshot" else [])
    test_data = loader.load_split(cfg["eval_split"])[:cfg["sample_size"]]
    print(f"评估集: {cfg['eval_split']} 前 {len(test_data)} 条 | "
          f"few-shot 示例: {len(examples)} 条")

    builder = PromptBuilder()
    client = LLMClient(cfg)
    parser = ResponseParser()
    evaluator = StrictEvaluator()

    result_dir = args.run_dir or make_result_dir(cfg["experiment_name"])
    os.makedirs(result_dir, exist_ok=True)
    manifest = os.path.join(result_dir, "run_config.json")
    with open(manifest, "a+", encoding="utf-8") as f:
        f.seek(0)
        existing = f.read()
        if existing and json.loads(existing) != cfg:
            raise ValueError("The run directory belongs to a different configuration.")
        if not existing:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

    checkpoint = os.path.join(result_dir, "checkpoint.jsonl")
    with open(checkpoint, "a+", encoding="utf-8") as f:
        f.seek(0)
        completed = {row["id"]: row["raw"] for row in map(json.loads, f)}
        missing = [sample for sample in test_data if sample["id"] not in completed]
        def predict(sample):
            return sample["id"], client.call(builder.build_messages(sample["text"], examples))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (sample_id, raw) in enumerate(pool.map(predict, missing), len(completed) + 1):
                f.write(json.dumps({"id": sample_id, "raw": raw}, ensure_ascii=False) + "\n")
                f.flush()
                completed[sample_id] = raw
                if i % 20 == 0 or i == len(test_data):
                    print(f"  {i}/{len(test_data)}", flush=True)

    records, raw_responses, predictions, golds = [], [], [], []
    for sample in test_data:
        raw = completed[sample["id"]]
        pred_entities = parser.parse(raw)
        records.append({"id": sample["id"], "text": sample["text"],
                        "entities": pred_entities, "gold": sample["entities"]})
        raw_responses.append({"id": sample["id"], "raw": raw})
        predictions.append(pred_entities)
        golds.append(sample["entities"])
    metrics = evaluator.compute(predictions, golds)
    metrics["samples"] = len(test_data)
    metrics["json_repairs"] = parser.repair_count
    metrics["parse_failures"] = parser.fail_count
    save_results(result_dir, cfg, records, metrics, raw_responses)

    overall = metrics["overall"]
    print("=" * 60)
    print(f"完成 | P={overall['precision']:.4f} "
          f"R={overall['recall']:.4f} F1={overall['f1']:.4f}")
    print(f"JSON 修复 {parser.repair_count} 次 | 解析失败 {parser.fail_count} 次")
    print(f"结果已保存: {result_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
