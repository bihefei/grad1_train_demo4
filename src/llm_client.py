import os
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI


class APIKeyError(Exception):
    """API Key没配置时抛出，给出明确提示"""


class LLMClient:
    """API调用"""

    def __init__(self, config, max_retries=3, retry_backoff=2.0):
        load_dotenv()  # 自动读取项目根目录的 .env
        key_name = config["env_key"]
        api_key = os.getenv(key_name)
        if not api_key or api_key.startswith("你的"):
            raise APIKeyError(
                f"请在 .env 文件里设置 {key_name}，"
                f"或参考 .env.example 创建该文件。"
            )
        self.client = OpenAI(api_key=api_key, base_url=config["base_url"], max_retries=0, timeout=45.0)
        self.model = config["model"]
        self.temperature = config["temperature"]
        self.max_tokens = config["max_tokens"]
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.call_count = 0

    def call(self, messages):
        """调用一次API，返回模型输出的原始字符串。失败自动重试。"""
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                self.call_count += 1
                return resp.choices[0].message.content or ""
            except (APIConnectionError, APIStatusError) as e:
                if isinstance(e, APIStatusError) and e.status_code not in (408, 429) and e.status_code < 500:
                    raise
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
        raise RuntimeError(f"API 调用失败（重试 {self.max_retries} 次）: {last_error}")
