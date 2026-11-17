"""GPU correctness test for PrimeRL FSDP -> M2N -> composed vLLM replay.

Run with the same Python environment on all ranks. A fresh output directory is
required; the launcher confines trainer and inference to disjoint local GPUs.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import safe_open

from prime_rl.inference.vllm.worker.m2n import M2NWeightUpdateWorker


def checkpoint_weights(path: str, step: int):
    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                yield name, (handle.get_tensor(name).float() + step / 128).bfloat16()


class ProbeM2NWorker(M2NWeightUpdateWorker):
    def receive_memory(self):
        loader = self.m2n_session.client._loader
        return {
            "rank": self.rank,
            "receive_budget_bytes": loader.geometry.receive_buffer_bytes,
            "receive_arena_bytes": loader.arena.numel(),
            "logical_receive_bytes": loader.buffer_layout.logical_bytes,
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
    def compare_native_load(self, checkpoint: str, step: int):
        before = {name: p.detach().clone() for name, p in self.raw_model.named_parameters()}
        self.raw_model.load_weights(checkpoint_weights(checkpoint, step))
        torch.cuda.synchronize()
        mismatches = [name for name, p in self.raw_model.named_parameters() if not torch.equal(before[name], p)]
        return {
            "rank": self.rank,
            "parameters": len(before),
            "mismatches": mismatches,
            "examples": {
                name: {
                    "actual": before[name].flatten()[:4].tolist(),
                    "expected": self.raw_model.get_parameter(name).flatten()[:4].tolist(),
                    "max_error": float((before[name].float() - self.raw_model.get_parameter(name).float()).abs().max()),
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
    from prime_rl.transports.weights.m2n.plan import parameter_aliases

    for alias, source in parameter_aliases(model).items():
        state[alias] = state[source]
    model.load_state_dict(state, strict=True)
    del state
    mesh = init_device_mesh("cuda", (args.trainers,))
    fully_shard(model, mesh=mesh)
    setup_logger("info")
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
        ParallelDims(dp_replicate=1, dp_shard=args.trainers, cp=1, pp=1, ep=1, world_size=args.trainers),
    )
    for step in range(args.rounds):
        if step:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.to_local().add_(1 / 128)
        sender.broadcast(model, step)
    sender.session.close()
    dist.destroy_process_group()


def generator(args):
    from vllm import LLM, SamplingParams

    from prime_rl.transports.weights.base import RECEIVER_READY_MARKER, SENDER_READY_MARKER
    from prime_rl.utils.pathing import get_broadcast_dir, get_step_path

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.generators,
        dtype="bfloat16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        max_model_len=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.3,
        enable_prefix_caching=False,
        worker_extension_cls="test_m2n.ProbeM2NWorker",
    )
    prompts = [{"prompt_token_ids": [1, 11, 23, 42]}]
    sampling = SamplingParams(temperature=0, max_tokens=8, detokenize=False)

    def generate():
        return [o.outputs[0].token_ids for o in llm.generate(prompts, sampling, use_tqdm=False)]

    reference = generate()
    llm.collective_rpc("corrupt")
    control = llm.collective_rpc("compare_native_load", args=(args.model, 0))
    assert all(result["mismatches"] for result in control), control
    llm.collective_rpc("corrupt")
    corrupted = generate()
    assert corrupted != reference, (corrupted, reference)
    host, port = args.endpoint.rsplit(":", 1)
    llm.collective_rpc("init_broadcaster", args=(host, int(port), 0, args.generators, 300, args.session))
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
        comparison = llm.collective_rpc("compare_native_load", args=(args.model, step))
        assert all(not result["mismatches"] for result in comparison), comparison
        assert actual == generate(), "M2N and native loading generated different tokens"
        if step == 0:
            assert actual == reference, (actual, reference)
            llm.collective_rpc("init_broadcaster", args=(host, int(port), 0, args.generators, 300, args.session))
        # A lost HTTP response may repeat the same version; it must not re-enter NCCL.
        llm.collective_rpc("update_weights_from_path", kwargs={"weight_version": step})
        memory = llm.collective_rpc("receive_memory")
        assert all(row["receive_arena_bytes"] <= args.receive_buffer_bytes for row in memory), memory
        if results:
            assert [row["arena_address"] for row in memory] == [row["arena_address"] for row in results[0]["memory"]]
        results.append({"step": step, "seconds": elapsed, "workers": comparison, "tokens": actual, "memory": memory})
        print("M2N_PASS " + json.dumps(results[-1]), flush=True)
    Path(args.output, "results.json").write_text(json.dumps({"control": control, "rounds": results}, indent=2))
    llm.collective_rpc("close_m2n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("endpoint")
    parser.add_argument("output")
    parser.add_argument("--trainers", type=int, default=1)
    parser.add_argument("--generators", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--receive-buffer-bytes", type=int, default=512 * 1024**2)
    parser.add_argument("--session", default=uuid4().hex)
    parser.add_argument("--role", choices=["trainer", "generator"])
    args = parser.parse_args()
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
        "--generators",
        str(args.generators),
        "--rounds",
        str(args.rounds),
        "--receive-buffer-bytes",
        str(args.receive_buffer_bytes),
        "--session",
        args.session,
    ]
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
