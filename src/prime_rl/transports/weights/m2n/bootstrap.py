"""Agree source and receiver geometry once before collective admission."""

import msgspec
from modelexpress.client import MxClient

from prime_rl.transports.weights.m2n.plan import TransferGeometry
from prime_rl.transports.weights.m2n.receiver import agree_receive_shards
from prime_rl.transports.weights.nixl.model_express import ModelExpressSession, Role


class M2NBootstrap:
    def __init__(self, server_url: str, session_id: str, role: Role, rank: int, timeout: float):
        client = MxClient(server_url=server_url)
        self.sources = ModelExpressSession(client, role, rank, f"m2n:{session_id}", f"{role}-{rank}")
        self.plans = ModelExpressSession(client, role, rank, f"m2n:{session_id}:plan", f"{role}-{rank}")
        self.timeout = timeout

    def publish_source(self, geometry: TransferGeometry) -> None:
        self.sources.publish(nixl_metadata=geometry.encode())

    def source(self) -> TransferGeometry:
        trainer = self.sources.wait_for("trainer", count=1, timeout=self.timeout)[0]
        return TransferGeometry.decode(self.sources.fetch(trainer).nixl_metadata)

    def agree(self, geometry: TransferGeometry) -> TransferGeometry:
        receivers = self.sources.wait_for("inference", count=geometry.inference_world_size, timeout=self.timeout)
        candidates = [
            msgspec.msgpack.decode(self.sources.fetch(peer).nixl_metadata, type=dict[str, int]) for peer in receivers
        ]
        agreed = agree_receive_shards(geometry, candidates)
        self.plans.publish(nixl_metadata=agreed.encode())
        return agreed

    def propose(self, geometry: TransferGeometry, candidates: dict[str, int]) -> TransferGeometry:
        self.sources.publish(nixl_metadata=msgspec.msgpack.encode(candidates))
        trainer = self.plans.wait_for("trainer", count=1, timeout=self.timeout)[0]
        agreed = TransferGeometry.decode(self.plans.fetch(trainer).nixl_metadata)
        if msgspec.structs.replace(agreed, receive_shards={}) != geometry:
            raise ValueError("M2N agreement changed source geometry")
        if any(candidates.get(name) != axis for name, axis in agreed.receive_shards.items()):
            raise ValueError("M2N agreement selects a receive region this worker cannot use")
        return agreed
