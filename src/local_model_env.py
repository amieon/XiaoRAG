"""本地 Hugging Face 模型目录的离线环境默认值。

只服务于"直接加载本地模型目录"的路径（`--local-model` 零样本标题分类、
transformer 微调分类器、`qwen_local` 抽取器）。远程 OpenAI 兼容服务与稠密检索的
显式下载开关（`allow_download`）不受影响。

必须在 `import torch` / `import transformers` / `import huggingface_hub` 之前调用：
`huggingface_hub.constants` 在导入时就把 `HF_HUB_OFFLINE` 读成模块常量，
`transformers` 的 hub kernels 开关同样在导入期解析，事后设置不生效。

已显式设置的环境变量一律保留（`setdefault`），需要联网时由调用方自己覆盖，
例如 `HF_HUB_OFFLINE=0` 或 `USE_HUB_KERNELS=1`。
"""
from __future__ import annotations

import os
import sys
from typing import MutableMapping


LOCAL_HF_OFFLINE_ENV: dict[str, str] = {
    # 不向 HF Hub 发起任何请求（含模型、tokenizer、kernel 的元数据检查）。
    "HF_HUB_OFFLINE": "1",
    # Transformers 自身的离线开关；与上面互为兜底。
    "TRANSFORMERS_OFFLINE": "1",
    # 关闭 hub 遥测上报。
    "HF_HUB_DISABLE_TELEMETRY": "1",
    # 禁止从 Hub 拉取 CUDA/attention kernel；离线环境会卡在连接超时。
    "USE_HUB_KERNELS": "0",
}

_EARLY_IMPORTED_MODULES = ("huggingface_hub", "transformers")


def configure_local_hf_offline(
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """写入本地离线默认值，返回各变量最终生效值（已显式设置的不覆盖）。"""
    target = os.environ if environ is None else environ
    return {name: target.setdefault(name, value) for name, value in LOCAL_HF_OFFLINE_ENV.items()}


def hf_offline_env_applied_too_late() -> bool:
    """transformers/huggingface_hub 已在本进程导入时，离线变量可能不再生效。"""
    return any(name in sys.modules for name in _EARLY_IMPORTED_MODULES)
