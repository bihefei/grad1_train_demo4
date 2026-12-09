import json
import os

# 必填字段
REQUIRED_KEYS = (
    "experiment_name", "provider", "model", "base_url", "env_key",
    "prompt_strategy", "num_shots", "temperature", "max_tokens",
    "seed", "sample_size", "eval_split", "data_dir",
)


class ConfigUtils:
    """配置相关的功能"""

    @staticmethod
    def load(path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"配置文件不存在: {path}")
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        ConfigUtils.validate(cfg, path)
        return cfg

    @staticmethod
    def validate(cfg, path=""):
        missing = [k for k in REQUIRED_KEYS if k not in cfg]
        if missing:
            raise ValueError(f"配置 {path} 缺少必填字段: {missing}")
        if cfg["prompt_strategy"] not in ("zero", "fewshot"):
            raise ValueError("prompt_strategy 只能是 zero 或 fewshot")
        if cfg["num_shots"] < 0:
            raise ValueError("num_shots 不能为负数")
        if cfg["sample_size"] <= 0:
            raise ValueError("sample_size 必须为正数")

    @staticmethod
    def override(cfg, args):
        """用命令行参数覆盖配置里的值，不改配置文件本身"""
        for key in ("sample_size", "temperature", "num_shots", "model"):
            value = getattr(args, key, None)
            if value is not None:
                cfg[key] = value
        ConfigUtils.validate(cfg)
        return cfg

    @staticmethod
    def summarize(cfg):
        keys = ("experiment_name", "provider", "model", "prompt_strategy",
                "num_shots", "temperature", "seed", "sample_size")
        return ", ".join(f"{k}={cfg[k]}" for k in keys)
