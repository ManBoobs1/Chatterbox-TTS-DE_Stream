import time
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
from typing import Any, Dict, Optional, List, Callable, TypeVar

import asyncio

T = TypeVar('T')
R = TypeVar('R')


class TaskState(Enum):
    QUEUED = "queued"
    PROCESSING_FIRST = "processing_first"
    PROCESSING_SECOND = "processing_second"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class QueuedRequest:
    id: str
    input: Any
    state: TaskState = TaskState.QUEUED
    error: Optional[Exception] = None
    first_phase_result: Any = None
    generators_count: int = 0
    completed_generators: int = 0
    first_fn: Callable = None
    second_fn: Callable = None
    # Per-sequence asyncio.Queue used by TwoPhaseScheduler. Each generator
    # pushes items, then a sentinel, into its own queue; the consumer drains
    # them in order. This replaces the legacy ``sequence_buffers`` +
    # ``generator_events`` pair, which required an asyncio.Event per item
    # plus a 10ms polling loop to coordinate.
    sequence_queues: Dict[int, "asyncio.Queue"] = field(default_factory=dict)
    next_sequence_to_yield: int = 0
    start_time: float = field(default_factory=time.time)
    completion_event: asyncio.Event = field(default_factory=asyncio.Event)
    # Set by ``_handle_first_phase`` AFTER ``generators_count`` and
    # ``sequence_queues`` have been populated. Consumers in
    # ``_yield_ordered_outputs`` must await this before iterating because
    # ``run()`` starts consuming concurrently with phase-1 execution.
    phase_one_ready: asyncio.Event = field(default_factory=asyncio.Event)
