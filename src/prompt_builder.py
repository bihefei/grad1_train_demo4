import json

from .data_loader import VALID_TYPES


class PromptBuilder:
    """把任务和示例拼成messages"""


    def build_system_prompt(self):
        type_list = " and ".join(f"'{t}'" for t in VALID_TYPES)
        rules = [
            "You are a named entity recognition (NER) expert.",
            f"Extract entities of exactly these two types: {type_list}.",
            "- Chemical: names of chemicals or drugs.",
            "- Disease: names of diseases or medical conditions.",
            "",
            "Output rules:",
            "1. Return ONLY a JSON object, no explanation, no markdown fences.",
            '2. Format: {"entities": [{"entity": "...", "type": "Chemical"}, ...]}',
            f'3. "type" must be one of {type_list}.',
            "4. Keep the entity text EXACTLY as in the input, including spaces, hyphens and apostrophes.",
            "5. If there is no entity, return {\"entities\": []}.",
        ]
        return "\n".join(rules)

    def _format_example(self, sample):
        """把一个样本转成few-shot示例文本。entity文本原样保留"""
        block = {"entities": [
            {"entity": e["entity"], "type": e["type"]}
            for e in sample["entities"]
            if e.get("type") in VALID_TYPES
        ]}
        return (
            f"Text: {sample['text']}\n"
            f"Answer: {json.dumps(block, ensure_ascii=False)}"
        )

    def build_user_prompt(self, text, examples=None):
        """构造user消息"""
        parts = []
        if examples:
            parts.append("Here are some examples. Follow the same format:\n")
            for i, ex in enumerate(examples, 1):
                parts.append(f"[Example {i}]\n{self._format_example(ex)}\n")
            parts.append("Now do the same for the following text.\n")
        parts.append(f"Text: {text}")
        parts.append("Answer:")
        return "\n".join(parts)

    def build_messages(self, text, examples=None):
        """返回 OpenAI 格式的 messages 列表。"""
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": self.build_user_prompt(text, examples)},
        ]
