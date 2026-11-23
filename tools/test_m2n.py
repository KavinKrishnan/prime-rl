"""GPU correctness test for PrimeRL FSDP -> M2N -> composed vLLM replay.

Run with the same Python environment on all ranks. A fresh output directory is
required; the launcher confines trainer and inference to disjoint local GPUs.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from math import prod
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import safe_open

from prime_rl.inference.vllm.worker.m2n import M2NWeightUpdateWorker


def native_library_paths() -> list[str]:
    paths = sorted(
        {
            str(Path(line.split()[-1]).resolve())
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libnccl_m2n.so" in line
        }
    )
    expected = os.environ.get("M2N_EXPECT_LIBRARY")
    if expected is not None:
        assert paths == [str(Path(expected).resolve())], (paths, expected)
    return paths


def checkpoint_weights(path: str, step: int | None):
    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                value = handle.get_tensor(name)
                yield name, value if step is None else (value.float() + step / 128).to(value.dtype)


def save_optimizer_reference(model, directory: Path, rank: int) -> str | None:
    """Build the oracle from current state, independently of the publisher's cached tensors."""
    from safetensors.torch import save_file
    from torch.distributed.tensor import DTensor

    from prime_rl.trainer.models.conversion_ops import apply_prime_to_hf
    from prime_rl.transports.weights.m2n.plan import parameter_aliases

    aliases = parameter_aliases(model)
    state = {}
    for name, value in sorted(model.state_dict().items()):
        if name in aliases or not value.is_floating_point():
            continue
        full = value.full_tensor() if isinstance(value, DTensor) else value
        if rank == 0:
            dtype = torch.float32 if model.keep_in_fp32_for_weight_transfer(name) else torch.bfloat16
            state[name] = full.to(dtype=dtype, device="cpu").contiguous()
        del full
    if rank != 0:
        return None
    apply_prime_to_hf(state, model.conversion_chain(model.config))
    directory.mkdir(parents=True)
    path = directory / "model.safetensors"
    save_file(state, path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ProbeM2NWorker(M2NWeightUpdateWorker):
    def receive_memory(self):
        loader = self.m2n_session.client._loader
        return {
            "rank": self.rank,
            "native_libraries": native_library_paths(),
            "receive_budget_bytes": loader.geometry.receive_buffer_bytes,
            "receive_arena_bytes": loader.arena.numel(),
            "logical_receive_bytes": loader.buffer_layout.logical_bytes,
            "physical_receive_bytes": loader.buffer_layout.physical_bytes,
            "full_logical_weight_bytes": sum(
                prod(tensor.shape) * torch.empty((), dtype=getattr(torch, tensor.dtype), device="meta").element_size()
                for tensor in loader.geometry.tensors
            ),
            "receive_shards": loader.geometry.receive_shards,
            "arena_address": loader.arena.data_ptr(),
            "torch_allocated_bytes": torch.cuda.memory_allocated(),
            "torch_reserved_bytes": torch.cuda.memory_reserved(),
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    def close_m2n(self):
        if self.m2n_session is not None:
            self.m2n_session.close()
            self.m2n_session = None

    @torch.no_grad()
    def corrupt(self):
        for p in self.raw_model.parameters():
            p.zero_()

    @torch.no_grad()
    def compare_native_load(self, checkpoint: str, step: int | None):
        from prime_rl.inference.vllm.worker.weight_transfer import (
            load_weights_checkpoint_layerwise,
            update_mla_absorbed_weights,
        )

        before = {name: p.detach().clone() for name, p in self.raw_model.state_dict().items()}
        load_weights_checkpoint_layerwise(
            self.raw_model, checkpoint_weights(checkpoint, step), self.model_runner.model_config, self.vllm_config
        )
        update_mla_absorbed_weights(self.raw_model)
        torch.cuda.synchronize()
        after = self.raw_model.state_dict()
        mismatches = [name for name, p in after.items() if not torch.equal(before[name], p)]
        return {
            "rank": self.rank,
            "parameters": len(before),
            "mismatches": mismatches,
            "examples": {
                name: {
                    "actual": before[name].flatten()[:4].tolist(),
                    "expected": after[name].flatten()[:4].tolist(),
                    "max_error": float((before[name].float() - after[name].float()).abs().max()),
                }
                for name in mismatches[:2]
            },
        }


def trainer(args):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from transformers import AutoConfig

    from prime_rl.configs.shared import M2NWeightBroadcastConfig
    from prime_rl.trainer.models import get_custom_causal_lm_cls
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    from prime_rl.trainer.parallel_dims import ParallelDims
    from prime_rl.transports.weights.m2n.transport import M2NWeightSender
    from prime_rl.utils.logger import setup_logger

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = "flash_attention_2"
    with torch.device("cuda"):
        model = get_custom_causal_lm_cls(config)(config).float()
    state = {name: tensor.float() for name, tensor in checkpoint_weights(args.model, 0)}
    from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime
    from prime_rl.transports.weights.m2n.plan import parameter_aliases

    apply_hf_to_prime(state, model.conversion_chain(config))
    for alias, source in parameter_aliases(model).items():
        state[alias] = state[source]
    model.load_state_dict(state, strict=True)
    del state
    setup_logger("info")
    parallel_dims = ParallelDims(
        dp_replicate=1, dp_shard=args.trainers, cp=1, pp=1, ep=args.trainer_ep, world_size=args.trainers
    )
    if args.optimizer_steps or args.trainer_ep > 1 or args.runtime_fusions:
        from prime_rl.configs.trainer import ModelConfig
        from prime_rl.trainer.model import setup_fsdp
        from prime_rl.trainer.moe_runtime import configure_moe_runtime

        model_config = ModelConfig(name=args.model, ep=args.trainer_ep, offload="none")
        if args.runtime_fusions:
            from prime_rl.trainer.models.fusions import apply_model_fusions

            apply_model_fusions(model, model_config.fusions.enabled)
        inject_prime_lm_head(model)
        configure_moe_runtime(model, model_config, parallel_dims)
        setup_fsdp(model, model_config, parallel_dims)
    else:
        mesh = init_device_mesh("cuda", (args.trainers,))
        fully_shard(model, mesh=mesh)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate) if args.optimizer_steps else None
    diagnostics = []
    previous_digest = None
    sender = M2NWeightSender(
        Path(args.output),
        M2NWeightBroadcastConfig(
            host=args.endpoint.rsplit(":", 1)[0],
            port=int(args.endpoint.rsplit(":", 1)[1]),
            session_id=args.session,
            inference_world_size=args.generators,
            timeout=300,
            receive_buffer_bytes=args.receive_buffer_bytes,
        ),
        parallel_dims,
    )
    for step in range(args.rounds):
        diagnostic = {"step": step, "rank": rank}
        if step and optimizer is not None:
            name, parameter = next((name, p) for name, p in model.named_parameters() if p.ndim == 1)
            before = parameter.to_local().detach().clone()
            optimizer.zero_grad(set_to_none=True)
            tokens = (torch.arange(16, device="cuda").reshape(1, -1) + 11 + rank + step).long()
            loss = model(input_ids=tokens, labels=tokens.roll(-1, dims=1), seq_lens=torch.tensor([16]))["loss"] / 16
            assert torch.isfinite(loss), loss
            loss.backward()
            optimizer.step()
            after = model.get_parameter(name).to_local().detach()
            change = (after - before).abs().max().item()
            assert change > 0, f"Optimizer did not change {name} on rank {rank}"
            diagnostic.update(
                loss=loss.item(), learning_rate=args.learning_rate, tracked_parameter=name, max_local_change=change
            )
        elif step:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.to_local().add_(1 / 128)
        if args.optimizer_steps:
            if rank == 0 and step >= 2:
                # The receiver acknowledged step-1 only after checking step-2's reference.
                shutil.rmtree(args.reference_dir / str(step - 2))
            reference = args.reference_dir / str(step)
            digest = save_optimizer_reference(model, reference, rank)
            if rank == 0:
                assert digest != previous_digest, "Optimizer did not change the wire-format reference"
                previous_digest = digest
                diagnostic["reference_sha256"] = digest
            dist.barrier()
            print("M2N_OPTIMIZER " + json.dumps(diagnostic), flush=True)
        sender.broadcast(model, step)
        diagnostic["native_libraries"] = native_library_paths()
        diagnostics.append(diagnostic)
        Path(args.output, f"trainer-{rank}-steps.json").write_text(json.dumps(diagnostics, indent=2))
    sender.session.close()
    dist.destroy_process_group()


def generator(args):
    from vllm import LLM, SamplingParams

    from prime_rl.transports.weights.base import RECEIVER_READY_MARKER, SENDER_READY_MARKER
    from prime_rl.utils.pathing import get_broadcast_dir, get_step_path

    engine_args = dict(
        model=args.model,
        tensor_parallel_size=args.generators,
        enable_expert_parallel=args.generator_ep,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        max_model_len=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.3,
        enable_prefix_caching=False,
        worker_extension_cls="test_m2n.ProbeM2NWorker",
        max_logprobs=-1,
    )
    llm = LLM(**engine_args)
    prompts = [{"prompt_token_ids": [1, 11, 23, 42]}]
    sampling = SamplingParams(temperature=0, max_tokens=8, detokenize=False)

    def generate():
        return [o.outputs[0].token_ids for o in llm.generate(prompts, sampling, use_tqdm=False)]

    def full_logprobs():
        outputs = llm.generate(
            prompts, SamplingParams(temperature=0, max_tokens=8, detokenize=False, logprobs=-1), use_tqdm=False
        )
        tokens = [output.outputs[0].token_ids for output in outputs]
        scores = [
            [[(token, step[token].logprob) for token in sorted(step)] for step in output.outputs[0].logprobs]
            for output in outputs
        ]
        return tokens, scores

    reference = generate()
    llm.collective_rpc("corrupt")
    control = llm.collective_rpc("compare_native_load", args=(args.model, 0))
    assert all(result["mismatches"] for result in control), control
    llm.collective_rpc("corrupt")
    corrupted = generate()
    assert corrupted != reference, (corrupted, reference)
    host, port = args.endpoint.rsplit(":", 1)
    init_args = (host, int(port), 0, args.generators, 300, args.session)
    init_kwargs = {"control_dir": str(get_broadcast_dir(Path(args.output)).resolve())}
    llm.collective_rpc("init_broadcaster", args=init_args, kwargs=init_kwargs)
    results = []
    for step in range(args.rounds):
        step_dir = get_step_path(get_broadcast_dir(Path(args.output)), step)
        deadline = time.monotonic() + 300
        while not (step_dir / SENDER_READY_MARKER).exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Trainer did not offer a policy")
            time.sleep(0.1)
        (step_dir / RECEIVER_READY_MARKER).touch()
        start = time.perf_counter()
        llm.collective_rpc("update_weights_from_path", kwargs={"weight_version": step})
        elapsed = time.perf_counter() - start
        actual = generate()
        if args.fresh_reference and step == args.rounds - 1:
            before_reload_tokens, before_reload_scores = full_logprobs()
        reference_path, reference_step = (
            (str(args.reference_dir / str(step)), None) if args.optimizer_steps else (args.model, step)
        )
        comparison = llm.collective_rpc("compare_native_load", args=(reference_path, reference_step))
        assert all(not result["mismatches"] for result in comparison), comparison
        assert actual == generate(), "M2N and native loading generated different tokens"
        if step == 0:
            assert actual == reference, (actual, reference)
            llm.collective_rpc("init_broadcaster", args=init_args, kwargs=init_kwargs)
        # A lost HTTP response may repeat the same version; it must not re-enter NCCL.
        llm.collective_rpc("update_weights_from_path", kwargs={"weight_version": step})
        memory = llm.collective_rpc("receive_memory")
        assert all(row["receive_arena_bytes"] <= args.receive_buffer_bytes for row in memory), memory
        if results:
            assert [row["arena_address"] for row in memory] == [row["arena_address"] for row in results[0]["memory"]]
        results.append({"step": step, "seconds": elapsed, "workers": comparison, "tokens": actual, "memory": memory})
        print("M2N_PASS " + json.dumps(results[-1]), flush=True)
    llm.collective_rpc("close_m2n")
    llm.llm_engine.engine_core.shutdown(timeout=30)
    fresh_check = None
    if args.fresh_reference:
        fresh_path = args.reference_dir / str(args.rounds - 1)
        shutil.copyfile(Path(args.model) / "config.json", fresh_path / "config.json")
        engine_args["model"] = str(fresh_path)
        llm = LLM(**engine_args)
        fresh_tokens, fresh_scores = full_logprobs()
        assert before_reload_tokens == fresh_tokens
        max_error = 0.0
        for actual_prompt, expected_prompt in zip(before_reload_scores, fresh_scores, strict=True):
            for actual_step, expected_step in zip(actual_prompt, expected_prompt, strict=True):
                assert [x[0] for x in actual_step] == [x[0] for x in expected_step]
                actual_values = torch.tensor([x[1] for x in actual_step])
                expected_values = torch.tensor([x[1] for x in expected_step])
                torch.testing.assert_close(actual_values, expected_values, rtol=0, atol=1e-5)
                max_error = max(max_error, (actual_values - expected_values).abs().max().item())
        fresh_check = {"tokens_equal": True, "max_abs_logprob_error": max_error, "logprob_atol": 1e-5}
        print("M2N_FRESH_ENGINE " + json.dumps(fresh_check), flush=True)
        llm.llm_engine.engine_core.shutdown(timeout=30)
    Path(args.output, "results.json").write_text(
        json.dumps(
            {
                "control": control,
                "rounds": results,
                "optimizer_steps": args.optimizer_steps,
                "runtime_fusions": args.runtime_fusions,
                "fresh_engine": fresh_check,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("endpoint")
    parser.add_argument("output")
    parser.add_argument("--trainers", type=int, default=1)
    parser.add_argument("--trainer-ep", type=int, default=1)
    parser.add_argument("--generators", type=int, default=1)
    parser.add_argument("--generator-ep", action="store_true")
    parser.add_argument("--fresh-reference", action="store_true")
    parser.add_argument("--runtime-fusions", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--receive-buffer-bytes", type=int, default=512 * 1024**2)
    parser.add_argument("--optimizer-steps", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--session", default=uuid4().hex)
    parser.add_argument("--role", choices=["trainer", "generator"])
    args = parser.parse_args()
    if args.optimizer_steps and args.reference_dir is None:
        parser.error("--optimizer-steps requires a fresh --reference-dir shared by local trainer and generator")
    if args.fresh_reference and not args.optimizer_steps:
        parser.error("--fresh-reference requires --optimizer-steps")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be finite and positive")
    if args.trainer_ep <= 0 or args.trainers % args.trainer_ep:
        parser.error("--trainer-ep must divide --trainers")
    if args.role:
        (trainer if args.role == "trainer" else generator)(args)
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    common = [
        args.model,
        args.endpoint,
        args.output,
        "--trainers",
        str(args.trainers),
        "--trainer-ep",
        str(args.trainer_ep),
        "--generators",
        str(args.generators),
        "--rounds",
        str(args.rounds),
        "--receive-buffer-bytes",
        str(args.receive_buffer_bytes),
        "--session",
        args.session,
    ]
    if args.optimizer_steps:
        common.extend(
            [
                "--optimizer-steps",
                "--learning-rate",
                str(args.learning_rate),
                "--reference-dir",
                str(args.reference_dir),
            ]
        )
    if args.generator_ep:
        common.append("--generator-ep")
    if args.fresh_reference:
        common.append("--fresh-reference")
    if args.runtime_fusions:
        common.append("--runtime-fusions")
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).parent) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        MX_NCCL_REFIT_GROUP_TIMEOUT_S="300",
        MX_NCCL_REFIT_TRANSFER_TIMEOUT_S="120",
        MX_NCCL_REFIT_COMM_INIT_TIMEOUT_S="120",
    )
    jobs = []
    try:
        for role in ("trainer", "generator"):
            devices = (
                range(args.trainers) if role == "trainer" else range(args.trainers, args.trainers + args.generators)
            )
            role_env = dict(env, CUDA_VISIBLE_DEVICES=",".join(map(str, devices)))
            command = ["uv", "run", "--no-project", "--python", sys.executable, "python"]
            if role == "trainer":
                command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.trainers}"]
            command += [str(Path(__file__).resolve()), *common, "--role", role]
            with (output / f"{role}.log").open("w") as log:
                jobs.append(
                    subprocess.Popen(
                        command, env=role_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                    )
                )
        deadline = time.monotonic() + 900
        while any(job.poll() is None for job in jobs):
            if any(job.poll() not in (None, 0) for job in jobs):
                raise RuntimeError(f"Worker failed; see {output}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"GPU test exceeded 900 seconds; see {output}")
            time.sleep(1)
        print((output / "results.json").read_text())
    finally:
        for job in jobs:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
        for job in jobs:
            job.wait(timeout=30)


if __name__ == "__main__":
    main()
