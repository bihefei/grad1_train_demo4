import json
import os

# 标签常量
VALID_TYPES = ("Chemical", "Disease")


class NERDataLoader:
    """读取jsonl数据"""

    def __init__(self, data_dir):
        self.data_dir = data_dir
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
