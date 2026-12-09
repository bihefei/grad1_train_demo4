import json
import os
import random

# 标签常量
VALID_TYPES = ("Chemical", "Disease")


class NERDataLoader:
    """读取jsonl数据、抽取few-shot示例"""

    def __init__(self, data_dir, seed=42, max_example_words=80):
        self.data_dir = data_dir
        self.seed = seed
        self.max_example_words = max_example_words
        self._cache = {}  # 不重复读盘

    def load_split(self, split):
        """读取train/dev/test，返回样本列表"""
        if split in self._cache:
            return self._cache[split]
        path = os.path.join(self.data_dir, f"{split}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到数据文件: {path}")
        samples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                # 统一字段，容忍缺字段
                samples.append({
                    "id": item.get("id", ""),
                    "text": item.get("text", ""),
                    "entities": item.get("entities", []),
                })
        self._cache[split] = samples
        return samples

    def sample_few_shots(self, n):
        """从train里抽n条适合当示例的样本。
        挑选标准：
        1. 必须有实体
        2. 优先两类实体都覆盖的例子
        3. 句子不要太长
        4. 用固定seed抽样
        """
        if n <= 0:
            return []
        rng = random.Random(self.seed)
        pool = [
            s for s in self.load_split("train")
            if s["entities"] and len(s["text"].split()) <= self.max_example_words
        ]
        both = [s for s in pool if set(VALID_TYPES).issubset(
            {e["type"] for e in s["entities"]})]
        both_ids = {id(s) for s in both}
        rest = [s for s in pool if id(s) not in both_ids]

        chosen = []
        for group in (both, rest):
            group = list(group)
            rng.shuffle(group)
            for s in group:
                if len(chosen) >= n:
                    break
                chosen.append(s)
            if len(chosen) >= n:
                break
        return chosen[:n]
