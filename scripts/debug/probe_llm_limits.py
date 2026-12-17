#!/usr/bin/env python3
"""探测 LLM 接口是否接受各档 max_tokens，定位“0 次调用 / 全部 error”的原因。

读取环境变量 XIAORAG_LLM_API_KEY（与 run_xiaorag.py 相同），不会打印密钥。
对 deepseek 兼容接口逐个发最小请求，打印 HTTP 状态码与服务端返回片段。

用法:
  $env:XIAORAG_LLM_API_KEY = "sk-..."
  .venv\\Scripts\\python.exe scripts\\debug\\probe_llm_limits.py `
      --base-url https://api.deepseek.com/v1 --model deepseek-flash
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib import error, request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def probe(url: str, api_key: str, model: str, max_tokens: int, timeout: float) -> None:
    payload = {
        "model": model, "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "返回 JSON：{\"ok\": true}"},
            {"role": "user", "content": "ping"},
        ],
    }
    req = request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            content = ""
            try:
                content = parsed["choices"][0]["message"]["content"]
            except Exception:
                pass
            usage = parsed.get("usage")
            print(f"max_tokens={max_tokens}: HTTP {resp.status} OK | usage={usage} | content={content[:80]!r}")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:600]
        print(f"max_tokens={max_tokens}: HTTP {exc.code} ERROR | {detail}")
    except Exception as exc:  # noqa: BLE001
        print(f"max_tokens={max_tokens}: EXC {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--api-key-env", default="XIAORAG_LLM_API_KEY")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 8192, 16384])
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    print(f"env {args.api_key_env}: {'SET len=' + str(len(api_key)) if api_key else 'MISSING'}")
    if not api_key:
        print("未设置密钥，后续请求会直接失败；请先在当前 PowerShell 里设置后再跑。")
        return 2
    url = args.base_url.rstrip("/") + "/chat/completions"
    print("POST", url, "model=", args.model)
    try:
        proxies = request.getproxies()
        print("proxies:", {k: v for k, v in proxies.items()})
    except Exception as exc:  # noqa: BLE001
        print("proxies: <failed>", exc)
    for tokens in args.tokens:
        probe(url, api_key, args.model, tokens, args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
