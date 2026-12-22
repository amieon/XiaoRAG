import importlib.util
for name in ("llama_cpp", "transformers", "qwen_vl_utils", "bitsandbytes", "torch", "accelerate"):
    print("  ", name, bool(importlib.util.find_spec(name)))
