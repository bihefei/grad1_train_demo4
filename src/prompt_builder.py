from .data_loader import VALID_TYPES


# 挑选few-shot示例，包含Chemical和Disease两类实体，句子短、标注清晰
FEW_SHOT_PROMPTS = [
    'Text: Angioedema due to ACE inhibitors : common and inadequately diagnosed .\n'
    'Answer: {"entities": [{"entity": "Angioedema", "type": "Disease"}, '
    '{"entity": "ACE inhibitors", "type": "Chemical"}]}',
    'Text: Warfarin - induced artery calcification is accelerated by growth and vitamin D .\n'
    'Answer: {"entities": [{"entity": "Warfarin", "type": "Chemical"}, '
    '{"entity": "artery calcification", "type": "Disease"}, '
    '{"entity": "vitamin D", "type": "Chemical"}]}',
    'Text: Effect of fucoidan treatment on collagenase - induced intracerebral hemorrhage in rats .\n'
    'Answer: {"entities": [{"entity": "fucoidan", "type": "Chemical"}, '
    '{"entity": "intracerebral hemorrhage", "type": "Disease"}]}',
]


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

    def build_user_prompt(self, text, num_shots=0):
        """构造user消息"""
        parts = []
        if num_shots > 0:
            parts.append("Here are some examples. Follow the same format:\n")
            for i, ex in enumerate(FEW_SHOT_PROMPTS[:num_shots], 1):
                parts.append(f"[Example {i}]\n{ex}\n")
            parts.append("Now do the same for the following text.\n")
        parts.append(f"Text: {text}")
        parts.append("Answer:")
        return "\n".join(parts)

    def build_messages(self, text, num_shots=0):
        """返回 OpenAI 格式的 messages 列表。"""
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": self.build_user_prompt(text, num_shots)},
        ]
