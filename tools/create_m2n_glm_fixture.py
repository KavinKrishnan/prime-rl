"""Write a deterministic reduced GLM-5 checkpoint for correctness qualification."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from prime_rl.trainer.models.conversion_ops import apply_prime_to_hf
from prime_rl.trainer.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from prime_rl.trainer.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--tokenizer-source", type=Path, help="Use this checkpoint's vocabulary and tokenizer for framework tests"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1729)
    token_config = {"vocab_size": 512, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2}
    if args.tokenizer_source:
        source_config = json.loads((args.tokenizer_source / "config.json").read_text())
        token_config = {
            "vocab_size": source_config["vocab_size"],
            **{name: source_config.get(name) for name in ("pad_token_id", "bos_token_id", "eos_token_id")},
        }
    config = GlmMoeDsaConfig(
        **token_config,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_routed_experts=32,
        num_experts_per_tok=4,
        first_k_dense_replace=1,
        kv_lora_rank=512,
        q_lora_rank=256,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        max_position_embeddings=4096,
        architectures=["GlmMoeDsaForCausalLM"],
    )
    model = GlmMoeDsaForCausalLM(config).float()
    state = {
        name: value.detach().to(torch.float32 if model.keep_in_fp32_for_weight_transfer(name) else torch.bfloat16)
        for name, value in model.state_dict().items()
    }
    apply_prime_to_hf(state, model.conversion_chain(config))
    state = {name: tensor.contiguous() for name, tensor in state.items()}
    config.save_pretrained(args.output)
    if args.tokenizer_source:
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
            shutil.copyfile(args.tokenizer_source / name, args.output / name)
    checkpoint = args.output / "model.safetensors"
    save_file(state, checkpoint)
    manifest = {
        "purpose": "Reduced random GLM-5 correctness fixture; not pretrained or full-model performance",
        "seed": 1729,
        "elements": sum(t.numel() for t in state.values()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "fp32_tensors": [name for name, tensor in state.items() if tensor.dtype == torch.float32],
    }
    (args.output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
