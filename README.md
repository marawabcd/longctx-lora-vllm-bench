# longctx-lora-vllm-bench

Lightweight, hardware-agnostic toolkit for benchmarking **long-context (16K–32K) LoRA fine-tuning** and **schema-constrained vLLM inference** on 27B–35B open-source LLMs (dense & MoE architectures) across both **AMD Instinct MI300X (ROCm, 192GB HBM3)** and **NVIDIA A100 (CUDA, 80GB)** GPUs.

## Key Engineering Focus
- **Response-Only Logits (`logits_to_keep`)**: Avoids materializing full-sequence FP32 logits `[1, 24576, 248320]` (>24 GB VRAM spike) on large-vocabulary LLMs by slicing hidden states strictly to active assistant response tokens prior to the LM head.
- **Full BF16 LoRA vs. 4-bit QLoRA Scaling**: Compares native BF16 LoRA on single-GPU 192GB HBM3 (MI300X) against 4-bit QLoRA with dual-level gradient checkpointing on 80GB GPUs.
- **Structured JSON Throughput**: Measures end-to-end latency, tokens/sec, and JSON schema validity under guided decoding on long multi-turn synthetic dialogues.

## Files
- `response_only_loss.py`: Standalone `ResponseOnlyLogitsMixin` illustrating exact `logits_to_keep` slicing for Hugging Face `Trainer`.
- `bench_vllm_json.py`: Synthetic long-context benchmark runner for vLLM guided JSON throughput profiling.

## Quick Start
```bash
python3 bench_vllm_json.py --model Qwen/Qwen3-32B --num-samples 20 --target-chars 24000
```
