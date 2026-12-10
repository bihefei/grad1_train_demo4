import json

import json_repair

from .data_loader import VALID_TYPES


class ResponseParser:
    """把模型原始输出整理成干净的entities列表"""

    def __init__(self):
        self.repair_count = 0
        self.fail_count = 0

    def repair_json(self, raw):
        """去掉模型输出外面可能带的Markdown格式"""
        text = (raw or "").strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.lstrip().startswith("json"):
                text = text.lstrip()[4:]
        return text.strip()

    def parse(self, raw):
        """解析模型输出，返回 [{"entity": str, "type": str}, ...]。"""
        cleaned = self.repair_json(raw)

        try:
            obj = json.loads(cleaned)
            repaired = False
        except json.JSONDecodeError:
            obj = json_repair.loads(cleaned)
            repaired = isinstance(obj, dict) and isinstance(obj.get("entities"), list)

        if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
            self.fail_count += 1
            return []
        if repaired:
            self.repair_count += 1

        entities = []
        for item in obj["entities"]:
            entity = item.get("entity", "")
            etype = item.get("type", "")
            if isinstance(entity, str) and entity.strip() and etype in VALID_TYPES:
                entities.append({"entity": entity.strip(), "type": etype})
        return entities
