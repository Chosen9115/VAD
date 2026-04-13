"""Metrics collection for agent architecture benchmarking."""

import time
from dataclasses import dataclass, field


@dataclass
class ComponentMetrics:
    component_id: str
    component_type: str
    latency_ms: float = 0
    tokens_in: int = 0
    tokens_out: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class RunMetrics:
    blueprint_name: str
    blueprint_version: int
    task: str
    timestamp: str = ""
    time_to_completion_ms: float = 0
    total_tokens: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    task_completed: bool = False
    task_correctness_score: float = 0
    task_correctness_reasoning: str = ""
    component_metrics: dict = field(default_factory=dict)
    output: str = ""

    def to_dict(self):
        return {
            "blueprint": self.blueprint_name,
            "version": self.blueprint_version,
            "task": self.task,
            "timestamp": self.timestamp,
            "metrics": {
                "time_to_completion_ms": round(self.time_to_completion_ms, 1),
                "total_tokens": self.total_tokens,
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "task_completed": self.task_completed,
                "task_correctness_score": self.task_correctness_score,
                "task_correctness_reasoning": self.task_correctness_reasoning,
            },
            "component_metrics": {
                cid: {
                    "type": cm.component_type,
                    "latency_ms": round(cm.latency_ms, 1),
                    "tokens_in": cm.tokens_in,
                    "tokens_out": cm.tokens_out,
                    **cm.extra,
                }
                for cid, cm in self.component_metrics.items()
            },
            "output": self.output,
        }


class MetricsCollector:
    """Wraps component execution with timing and token counting."""

    def __init__(self):
        self.components: dict[str, ComponentMetrics] = {}
        self._start_time: float = 0

    def start_run(self):
        self._start_time = time.time()

    def elapsed_ms(self) -> float:
        return (time.time() - self._start_time) * 1000

    def start_component(self, component_id: str, component_type: str):
        self.components[component_id] = ComponentMetrics(
            component_id=component_id,
            component_type=component_type,
        )
        return time.time()

    def end_component(
        self,
        component_id: str,
        start_time: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        extra: dict | None = None,
    ):
        cm = self.components[component_id]
        cm.latency_ms = (time.time() - start_time) * 1000
        cm.tokens_in = tokens_in
        cm.tokens_out = tokens_out
        if extra:
            cm.extra = extra
