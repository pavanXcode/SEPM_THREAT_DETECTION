"""FastAPI live simulation server and REST/WebSocket API."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.core.bus import EventBus
from src.core.events import Action, Alert
from src.core.state import NetworkState
from src.detect.rules import BaseDetector, RulesDetector
from src.features.windows import StreamingWindowBuilder
from src.response.engine import ResponseEngine
from src.server.hub import WebSocketHub, summarize_tick_flows
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology

STATIC_DIR = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    seed: int = 7
    difficulty: str = "medium"
    speedup: float = Field(default=30.0, ge=0.0, le=5000.0)
    response_on: bool = True
    campaigns: list[str] = Field(default_factory=lambda: ["credential_theft"])
    duration_s: int = Field(default=900, ge=60, le=86400)
    detector: str = "rules"


class DetectorSwitchRequest(BaseModel):
    detector: str = Field(pattern="^(rules|ml|ensemble)$")


class LiveSimulationManager:
    """Coordinates the live simulator loop, detector, response engine, and metrics."""

    def __init__(self, config_dir: Path = Path("configs")) -> None:
        self.config_dir = config_dir
        self.topology = NetworkTopology.from_yaml(config_dir / "topology.yaml")
        self._zone_map = {h: self.topology.get_zone(h) for h in self.topology.all_hosts()}
        self.hub = WebSocketHub()

        self.state = NetworkState(now=0)
        self.alerts: list[Alert] = []
        self.actions: list[Action] = []
        self.host_risks: dict[str, float] = {}
        self.host_predictions: dict[str, dict[str, float]] = {}
        self.ground_truth_stages: dict[str, str] = {}

        self.status: str = "idle"
        self.paused: bool = False
        self.current_t: int = 0
        self.speedup: float = 30.0
        self.active_detector_name: str = "rules"
        self.response_on: bool = True

        self._run_task: asyncio.Task[None] | None = None
        self._drain_task: asyncio.Task[None] | None = None
        self._stop_requested: bool = False

        # Live metrics
        self._first_attack_ts: int | None = None
        self._first_alert_ts: int | None = None
        self._first_action_ts: int | None = None
        self._exfiltrated_bytes: int = 0
        self._benign_suppressed: int = 0
        self._scheduler: CampaignScheduler | None = None
        self._detector: BaseDetector | None = None
        self._response_engine: ResponseEngine | None = None

    def _build_detector(self, name: str, bus: EventBus) -> BaseDetector:
        self.active_detector_name = name
        # MLDetector and EnsembleDetector will be plugged in at Step 12
        return RulesDetector.from_yaml(self.config_dir / "thresholds.yaml", self.topology, bus)

    def current_metrics(self) -> dict[str, Any]:
        ttd = (
            (self._first_alert_ts - self._first_attack_ts)
            if (self._first_alert_ts is not None and self._first_attack_ts is not None)
            else None
        )
        ttr = (
            (self._first_action_ts - self._first_alert_ts)
            if (self._first_action_ts is not None and self._first_alert_ts is not None)
            else None
        )
        exfil = (
            self._scheduler.total_exfiltrated_bytes()
            if self._scheduler is not None
            else self._exfiltrated_bytes
        )
        return {
            "t": self.current_t,
            "status": self.status,
            "detector": self.active_detector_name,
            "response_on": self.response_on,
            "time_to_detect_s": ttd,
            "time_to_respond_s": ttr,
            "exfiltrated_bytes": exfil,
            "hosts_isolated": self.state.isolated_count(self.current_t),
            "alerts_count": len(self.alerts),
            "actions_count": len(self.actions),
            "benign_suppressed": self._benign_suppressed,
            "business_disruption_min": round(self._benign_suppressed / 60.0, 2),
        }

    async def start_run(self, req: RunRequest) -> dict[str, Any]:
        await self.stop_run()

        self.state = NetworkState(now=0)
        self.alerts = []
        self.actions = []
        self.host_risks = {}
        self.host_predictions = {}
        self.ground_truth_stages = {}
        self.current_t = 0
        self.paused = False
        self._stop_requested = False
        self.speedup = req.speedup
        self.response_on = req.response_on
        self._first_attack_ts = None
        self._first_alert_ts = None
        self._first_action_ts = None
        self._exfiltrated_bytes = 0
        self._benign_suppressed = 0

        bus = EventBus()
        builder = StreamingWindowBuilder(topology=self.topology, bus=bus, emit_interval_s=60)
        detector = self._build_detector(req.detector, bus)
        resp = ResponseEngine.from_yaml(
            self.config_dir / "playbooks.yaml",
            topology=self.topology,
            state=self.state,
            bus=bus,
            enabled=req.response_on,
        )
        self._detector = detector
        self._response_engine = resp

        def _on_alert(al: Alert) -> None:
            self.alerts.append(al)
            self.host_risks[al.host] = al.risk
            if al.next_stage_probs:
                self.host_predictions[al.host] = al.next_stage_probs
            if self._first_alert_ts is None:
                self._first_alert_ts = al.ts
            self.hub.on_alert(al)

        def _on_action(act: Action) -> None:
            self.actions.append(act)
            if (
                act.result == "applied"
                and act.action != "log_watch"
                and self._first_action_ts is None
            ):
                self._first_action_ts = act.ts
            self.hub.on_action(act)

        bus.subscribe("flow", builder.on_flow)
        bus.subscribe("auth", builder.on_auth)
        bus.subscribe("dns", builder.on_dns)
        bus.subscribe("window", detector.handle_window)
        bus.subscribe("alert", _on_alert)
        bus.subscribe("alert", resp.handle_alert)
        bus.subscribe("window", resp.handle_window)
        bus.subscribe("action", _on_action)
        bus.subscribe("prediction", self.hub.on_prediction)
        bus.subscribe("state", self.hub.on_state)

        rng = np.random.default_rng(req.seed)
        sched = CampaignScheduler.from_yaml(
            self.config_dir / "campaigns.yaml",
            topology=self.topology,
            campaign_types=req.campaigns,
            difficulty=req.difficulty,
            rng=rng,
            start_ts=0,
            duration_s=req.duration_s,
        )
        self._scheduler = sched
        engine = SimulatorEngine(
            topology=self.topology,
            seed=req.seed,
            duration_s=req.duration_s,
            state=self.state,
            bus=bus,
            campaign_scheduler=sched,
        )

        self.status = "running"
        self.hub.emit("run_status", 0, {"status": "running", "seed": req.seed})
        self._run_task = asyncio.create_task(self._run_loop(engine, builder, req.duration_s))
        return {"status": "started", "seed": req.seed, "duration_s": req.duration_s}

    async def _run_loop(
        self,
        engine: SimulatorEngine,
        builder: StreamingWindowBuilder,
        duration_s: int,
    ) -> None:
        try:
            for _ in range(duration_s):
                if self._stop_requested:
                    break
                while self.paused and not self._stop_requested:
                    await asyncio.sleep(0.05)

                t0 = time.perf_counter()
                tick = engine.step()
                self.current_t = tick.ts
                self._benign_suppressed = engine.total_benign_suppressed

                for lbl in tick.labels:
                    if self._first_attack_ts is None:
                        self._first_attack_ts = lbl.ts
                    self.ground_truth_stages[lbl.attacker_host] = lbl.stage
                    self.hub.on_label(lbl)

                builder.advance_to(tick.ts)

                self.hub.emit("tick", tick.ts, {"t": tick.ts, "duration_s": duration_s})
                if tick.flows:
                    summary = summarize_tick_flows(tick.ts, tick.flows, self._zone_map)
                    self.hub.emit("flow_summary", tick.ts, summary)

                if tick.ts % 5 == 0:
                    self.hub.emit("metric", tick.ts, self.current_metrics())

                if self.speedup > 0.0:
                    target = 1.0 / self.speedup
                    elapsed = time.perf_counter() - t0
                    if elapsed < target:
                        await asyncio.sleep(target - elapsed)
                    elif tick.ts % 10 == 0:
                        await asyncio.sleep(0)
                else:
                    if tick.ts % 20 == 0:
                        await asyncio.sleep(0)

            builder.advance_to(duration_s)
            self.status = "completed"
            self.hub.emit("metric", self.current_t, self.current_metrics())
            self.hub.emit("run_status", self.current_t, {"status": "completed"})
            await self.hub.flush_now()
        except asyncio.CancelledError:
            self.status = "stopped"
            raise

    async def stop_run(self) -> None:
        self._stop_requested = True
        if self._run_task is not None and not self._run_task.done():
            self._run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._run_task
        self._run_task = None
        if self.status == "running":
            self.status = "stopped"

    def run_headless_compare(self, req: RunRequest) -> dict[str, Any]:
        """Run the same seed synchronously with response OFF vs ON for comparison."""
        results: dict[str, Any] = {}
        for label_key, resp_on in (("response_off", False), ("response_on", True)):
            bus = EventBus()
            state = NetworkState(now=0)
            builder = StreamingWindowBuilder(topology=self.topology, bus=bus, emit_interval_s=60)
            detector = self._build_detector(req.detector, bus)
            resp = ResponseEngine.from_yaml(
                self.config_dir / "playbooks.yaml",
                topology=self.topology,
                state=state,
                bus=bus,
                enabled=resp_on,
            )
            alerts_list: list[Alert] = []
            actions_list: list[Action] = []
            first_attack: int | None = None
            first_alert: int | None = None
            first_action: int | None = None

            def _cap_alert(al: Alert, lst: list[Alert] = alerts_list) -> None:
                nonlocal first_alert
                lst.append(al)
                if first_alert is None:
                    first_alert = al.ts

            def _cap_act(act: Action, lst: list[Action] = actions_list) -> None:
                nonlocal first_action
                lst.append(act)
                if act.result == "applied" and act.action != "log_watch" and first_action is None:
                    first_action = act.ts

            bus.subscribe("flow", builder.on_flow)
            bus.subscribe("auth", builder.on_auth)
            bus.subscribe("dns", builder.on_dns)
            bus.subscribe("window", detector.handle_window)
            bus.subscribe("alert", _cap_alert)
            bus.subscribe("alert", resp.handle_alert)
            bus.subscribe("window", resp.handle_window)
            bus.subscribe("action", _cap_act)

            rng = np.random.default_rng(req.seed)
            sched = CampaignScheduler.from_yaml(
                self.config_dir / "campaigns.yaml",
                topology=self.topology,
                campaign_types=req.campaigns,
                difficulty=req.difficulty,
                rng=rng,
                start_ts=0,
                duration_s=req.duration_s,
            )
            eng = SimulatorEngine(
                topology=self.topology,
                seed=req.seed,
                duration_s=req.duration_s,
                state=state,
                bus=bus,
                campaign_scheduler=sched,
            )
            for tick in eng.run(speedup=0.0):
                for lbl in tick.labels:
                    if first_attack is None:
                        first_attack = lbl.ts
                builder.advance_to(tick.ts)
            builder.advance_to(req.duration_s)

            results[label_key] = {
                "exfiltrated_bytes": sched.total_exfiltrated_bytes(),
                "alerts_count": len(alerts_list),
                "actions_count": len(actions_list),
                "time_to_detect_s": (first_alert - first_attack)
                if (first_alert is not None and first_attack is not None)
                else None,
                "time_to_respond_s": (first_action - first_alert)
                if (first_action is not None and first_alert is not None)
                else None,
                "benign_suppressed": eng.total_benign_suppressed,
                "business_disruption_min": round(eng.total_benign_suppressed / 60.0, 2),
            }
        return results


def create_app(
    config_dir: Path = Path("configs"),
    auto_demo: RunRequest | None = None,
) -> FastAPI:
    manager = LiveSimulationManager(config_dir=config_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        manager.hub.bind_loop(asyncio.get_running_loop())
        manager._drain_task = asyncio.create_task(manager.hub.drain_loop())
        if auto_demo is not None:
            await manager.start_run(auto_demo)
        try:
            yield
        finally:
            await manager.stop_run()
            if manager._drain_task is not None:
                manager._drain_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await manager._drain_task

    app = FastAPI(title="Sentinel Range Live Simulator", lifespan=lifespan)
    app.state.manager = manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="Dashboard not found")
        return FileResponse(idx)

    @app.get("/topology")
    async def get_topology() -> dict[str, Any]:
        return manager.topology.to_graph_payload()

    @app.post("/run")
    async def post_run(req: RunRequest) -> dict[str, Any]:
        return await manager.start_run(req)

    @app.post("/pause")
    async def post_pause() -> dict[str, Any]:
        manager.paused = True
        manager.status = "paused"
        manager.hub.emit("run_status", manager.current_t, {"status": "paused"})
        return {"status": "paused"}

    @app.post("/resume")
    async def post_resume() -> dict[str, Any]:
        manager.paused = False
        if manager._run_task is not None and not manager._run_task.done():
            manager.status = "running"
        manager.hub.emit("run_status", manager.current_t, {"status": manager.status})
        return {"status": manager.status}

    @app.post("/stop")
    async def post_stop() -> dict[str, Any]:
        await manager.stop_run()
        return {"status": "stopped"}

    @app.post("/compare")
    async def post_compare(req: RunRequest) -> dict[str, Any]:
        return manager.run_headless_compare(req)

    @app.get("/state")
    async def get_state() -> dict[str, Any]:
        return manager.state.snapshot(manager.current_t)

    @app.get("/alerts")
    async def get_alerts() -> list[dict[str, Any]]:
        return [a.to_dict() for a in reversed(manager.alerts[-200:])]

    @app.get("/actions")
    async def get_actions() -> list[dict[str, Any]]:
        return [a.to_dict() for a in reversed(manager.actions[-200:])]

    @app.get("/risk/{host}")
    async def get_risk(host: str) -> dict[str, Any]:
        return {
            "host": host,
            "risk": manager.host_risks.get(host, 0.0),
            "next_stage_probs": manager.host_predictions.get(host, {}),
            "isolated": manager.state.is_isolated(host, manager.current_t),
            "rate_limited": manager.state.is_rate_limited(host, manager.current_t),
            "ground_truth_stage": manager.ground_truth_stages.get(host),
        }

    @app.get("/metrics")
    async def get_metrics() -> dict[str, Any]:
        return manager.current_metrics()

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await manager.hub.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            manager.hub.disconnect(ws)
        except Exception:
            manager.hub.disconnect(ws)

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sentinel Range live server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--detector", default="rules")
    parser.add_argument("--speedup", type=float, default=30.0)
    args = parser.parse_args()

    demo_req = (
        RunRequest(
            seed=args.seed,
            detector=args.detector,
            speedup=args.speedup,
            response_on=True,
            campaigns=["credential_theft"],
            duration_s=900,
        )
        if args.demo
        else None
    )
    if args.demo:
        webbrowser.open(f"http://{args.host}:{args.port}/")

    live_app = create_app(auto_demo=demo_req)
    uvicorn.run(live_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
