"""跨平台子进程输出编码兜底。

在中文 Windows 上，父进程的 subprocess.run(text=True) 默认按 locale（GBK）解码，
而子进程可能按 UTF-8 输出（例如环境里设置了 PYTHONIOENCODING=utf-8 或开了
PYTHONUTF8），于是 _readerthread 抛 UnicodeDecodeError。测试里捕获命令行输出的调用
统一让子进程与父进程都使用 UTF-8，避免依赖运行者的 shell 编码。
"""
from __future__ import annotations

import os
import subprocess

import pytest

_ORIGINAL_RUN = subprocess.run


def _run_with_utf8(*args, **kwargs):
    if kwargs.get("text") or kwargs.get("universal_newlines"):
        kwargs.setdefault("encoding", "utf-8")
        kwargs.setdefault("errors", "replace")
        env = kwargs.get("env")
        env = dict(os.environ if env is None else env)
        env["PYTHONIOENCODING"] = "utf-8"
        kwargs["env"] = env
    return _ORIGINAL_RUN(*args, **kwargs)


@pytest.fixture(autouse=True, scope="session")
def _utf8_subprocess_output():
    subprocess.run = _run_with_utf8
    try:
        yield
    finally:
        subprocess.run = _ORIGINAL_RUN
