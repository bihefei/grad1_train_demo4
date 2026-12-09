from collections import Counter

from .data_loader import VALID_TYPES


class StrictEvaluator:
    """计算P/R/F1，支持整体与各实体类别分别统计"""

    @staticmethod
    def to_counter(entities):
        """转成(entity, type)，保留重复实体，严格计数。"""
        return Counter((e["entity"], e["type"]) for e in entities)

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
            pred, gold = self.to_counter(pred_ents), self.to_counter(gold_ents)
            for key in pred & gold:
                n = min(pred[key], gold[key])
                total["tp"] += n
                per_type[key[1]]["tp"] += n
            for key, count in (pred - gold).items():
                total["fp"] += count
                per_type[key[1]]["fp"] += count
            for key, count in (gold - pred).items():
                total["fn"] += count
                per_type[key[1]]["fn"] += count

        result = {"overall": self._prf(total["tp"], total["fp"], total["fn"]),
                  "per_type": {}}
        for etype in VALID_TYPES:
            c = per_type[etype]
            result["per_type"][etype] = self._prf(c["tp"], c["fp"], c["fn"])
        return result
