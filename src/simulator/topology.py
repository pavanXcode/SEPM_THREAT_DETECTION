"""NetworkX topology builder and query helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from src.core.config import TopologyConfig, load_validated_config


class NetworkTopology:
    """Directed enterprise network graph built from ``configs/topology.yaml``."""

    def __init__(self, config: TopologyConfig) -> None:
        self.config = config
        self.graph: nx.DiGraph = nx.DiGraph()
        self._zone_hosts: dict[str, list[str]] = {}
        self._role_hosts: dict[str, list[str]] = {}
        self._build()

    @classmethod
    def from_yaml(cls, path: Path) -> NetworkTopology:
        """Load and validate a topology YAML file into a ``NetworkTopology``."""
        cfg = load_validated_config(path, TopologyConfig)
        return cls(cfg)

    def _build(self) -> None:
        subnet_idx = 10
        for zone in self.config.zones:
            hosts: list[str] = []
            for idx in range(1, zone.count + 1):
                host_id = f"{zone.prefix}-{idx:02d}"
                ip = f"10.{subnet_idx}.0.{idx}" if zone.role != "external" else f"198.51.100.{idx}"
                self.graph.add_node(
                    host_id,
                    host=host_id,
                    zone=zone.name,
                    role=zone.role,
                    criticality=zone.criticality,
                    ip=ip,
                )
                hosts.append(host_id)
                self._role_hosts.setdefault(zone.role, []).append(host_id)
            self._zone_hosts[zone.name] = hosts
            subnet_idx += 1

        for rule in self.config.allowed_connections:
            src_hosts = self._zone_hosts.get(rule.from_zone, [])
            dst_hosts = self._zone_hosts.get(rule.to_zone, [])
            for src in src_hosts:
                for dst in dst_hosts:
                    if src == dst:
                        continue
                    if self.graph.has_edge(src, dst):
                        existing = set(self.graph[src][dst]["ports"])
                        existing.update(rule.ports)
                        self.graph[src][dst]["ports"] = sorted(existing)
                    else:
                        self.graph.add_edge(src, dst, ports=sorted(set(rule.ports)))

    def all_hosts(self) -> list[str]:
        return list(self.graph.nodes)

    def internal_hosts(self) -> list[str]:
        return [
            n for n, data in self.graph.nodes(data=True) if data.get("role") != "external"
        ]

    def hosts_by_zone(self, zone: str) -> list[str]:
        return list(self._zone_hosts.get(zone, []))

    def hosts_by_role(self, role: str) -> list[str]:
        return list(self._role_hosts.get(role, []))

    def get_zone(self, host: str) -> str:
        return str(self.graph.nodes[host]["zone"])

    def get_role(self, host: str) -> str:
        return str(self.graph.nodes[host]["role"])

    def get_criticality(self, host: str) -> float:
        if host not in self.graph:
            return 0.2
        return float(self.graph.nodes[host]["criticality"])

    def is_allowed(self, src: str, dst: str, port: int | None = None) -> bool:
        if not self.graph.has_edge(src, dst):
            return False
        if port is None:
            return True
        return port in self.graph[src][dst]["ports"]

    def allowed_ports(self, src: str, dst: str) -> list[int]:
        if not self.graph.has_edge(src, dst):
            return []
        return list(self.graph[src][dst]["ports"])

    def reachable_hosts(self, src: str) -> list[str]:
        if src not in self.graph:
            return []
        return list(self.graph.successors(src))

    def to_graph_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable nodes/edges structure for the UI."""
        nodes = [
            {
                "id": n,
                "zone": data["zone"],
                "role": data["role"],
                "criticality": data["criticality"],
                "ip": data["ip"],
            }
            for n, data in self.graph.nodes(data=True)
        ]
        edges = [
            {"source": u, "target": v, "ports": data["ports"]}
            for u, v, data in self.graph.edges(data=True)
        ]
        return {"nodes": nodes, "edges": edges}
