"""Synthetic long-context structured-JSON inference benchmark for vLLM (ROCm / CUDA)."""
from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

SYNTHETIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "category": {"type": "string", "enum": ["billing", "technical", "shipping", "general"]},
        "escalate": {"type": "boolean"},
        "key_entities": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "category", "escalate", "key_entities"],
}


def build_synthetic_prompts(num_samples: int, target_chars: int) -> List[str]:
    filler = "Turn log: user asked about order status, billing adjustment, and warranty coverage. "
    repeats = max(1, target_chars // len(filler))
    prompts = []
    for i in range(num_samples):
        body = (filler * repeats)[:target_chars]
        prompts.append(
            f"Read the synthetic transcript #{i} below and output valid JSON matching the schema.\n\n{body}"
        )
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-context vLLM guided JSON benchmark")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--target-chars", type=int, default=20000)
    parser.add_argument("--max-model-len", type=int, default=32768)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    prompts = build_synthetic_prompts(args.num_samples, args.target_chars)
    llm = LLM(model=args.model, max_model_len=args.max_model_len, dtype="bfloat16")
    params = SamplingParams(
        temperature=0.0,
        max_tokens=512,
        guided_decoding=GuidedDecodingParams(json=SYNTHETIC_SCHEMA),
    )

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - t0

    valid = 0
    total_out_tokens = 0
    for out in outputs:
        text = out.outputs[0].text
        total_out_tokens += len(out.outputs[0].token_ids)
        try:
            json.loads(text)
            valid += 1
        except Exception:
            pass

    print(
        json.dumps(
            {
                "model": args.model,
                "samples": len(outputs),
                "valid_json_rate": round(valid / max(1, len(outputs)), 4),
                "elapsed_sec": round(elapsed, 2),
                "avg_sec_per_sample": round(elapsed / max(1, len(outputs)), 2),
                "output_toks_per_sec": round(total_out_tokens / max(1e-6, elapsed), 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
