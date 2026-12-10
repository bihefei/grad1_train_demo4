from collections import Counter

from .data_loader import VALID_TYPES


class StrictEvaluator:
    """计算P/R/F1，支持整体与各实体类别分别统计"""

    @staticmethod
    def to_set(entities):
        """转成(entity, type)集合，同一实体重复出现只算一次"""
        return {(e["entity"], e["type"]) for e in entities}

    @staticmethod
    def _prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        return {"precision": precision, "recall": recall, "f1": f1,
                "tp": tp, "fp": fp, "fn": fn}

    def compute(self, predictions, golds):        
        total = Counter()
        per_type = {t: Counter() for t in VALID_TYPES}

        for pred_ents, gold_ents in zip(predictions, golds):
            pred, gold = self.to_set(pred_ents), self.to_set(gold_ents)
            for key in pred & gold:
                total["tp"] += 1
                per_type[key[1]]["tp"] += 1
            for key in pred - gold:
                total["fp"] += 1
                per_type[key[1]]["fp"] += 1
            for key in gold - pred:
                total["fn"] += 1
                per_type[key[1]]["fn"] += 1

        result = {"overall": self._prf(total["tp"], total["fp"], total["fn"]),
                  "per_type": {}}
        for etype in VALID_TYPES:
            c = per_type[etype]
            result["per_type"][etype] = self._prf(c["tp"], c["fp"], c["fn"])
        return result
