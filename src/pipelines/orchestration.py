from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal


class PipelineError(RuntimeError):
    pass


class DependencyNotAvailable(PipelineError):
    pass


@dataclass(frozen=True)
class Artifact:
    """Reference to a persisted artifact produced by a pipeline step."""

    name: str
    path: str
    content_type: str | None = None
    meta: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclass
class StepResult:
    outputs: Dict[str, Any] = dataclasses.field(default_factory=dict)
    artifacts: List[Artifact] = dataclasses.field(default_factory=list)
    metrics: Dict[str, float] = dataclasses.field(default_factory=dict)


@dataclass
class JobState:
    job_id: str
    created_at: float
    updated_at: float
    status: Literal["pending", "running", "done", "failed"]
    error: str | None = None
    inputs: Dict[str, Any] = dataclasses.field(default_factory=dict)
    steps: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)

    def mark_step_done(self, step_name: str, result: StepResult) -> None:
        self.steps[step_name] = {
            "done": True,
            "updated_at": time.time(),
            "outputs": result.outputs,
            "artifacts": [dataclasses.asdict(a) for a in result.artifacts],
            "metrics": result.metrics,
        }
        self.updated_at = time.time()

    def is_step_done(self, step_name: str) -> bool:
        return bool(self.steps.get(step_name, {}).get("done"))

    def get_step_outputs(self, step_name: str) -> Dict[str, Any]:
        return dict(self.steps.get(step_name, {}).get("outputs") or {})


class JobCheckpointStore:
    """Filesystem-backed checkpointing.

    Structure:
      root/
        <job_id>/
          state.json
          artifacts/
            ...
    """

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return self.root_dir / job_id

    def artifacts_dir(self, job_id: str) -> Path:
        p = self.job_dir(job_id) / "artifacts"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def state_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "state.json"

    def create_job(self, inputs: Dict[str, Any]) -> JobState:
        job_id = uuid.uuid4().hex
        job_dir = self.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=False)
        self.artifacts_dir(job_id)
        now = time.time()
        state = JobState(
            job_id=job_id,
            created_at=now,
            updated_at=now,
            status="pending",
            inputs=dict(inputs),
        )
        self.save_state(state)
        return state

    def load_state(self, job_id: str) -> JobState:
        p = self.state_path(job_id)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return JobState(**raw)

    def save_state(self, state: JobState) -> None:
        self.job_dir(state.job_id).mkdir(parents=True, exist_ok=True)
        p = self.state_path(state.job_id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(state), indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(p)

    def persist_bytes(self, job_id: str, name: str, data: bytes) -> Artifact:
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
        if not safe:
            safe = uuid.uuid4().hex
        path = self.artifacts_dir(job_id) / safe
        path.write_bytes(data)
        return Artifact(name=name, path=str(path))

    def persist_text(self, job_id: str, name: str, text: str) -> Artifact:
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
        if not safe:
            safe = uuid.uuid4().hex
        path = self.artifacts_dir(job_id) / safe
        path.write_text(text, encoding="utf-8")
        return Artifact(name=name, path=str(path), content_type="text/plain")

    def persist_path(self, job_id: str, name: str, src_path: str | Path) -> Artifact:
        src = Path(src_path)
        if not src.exists():
            raise FileNotFoundError(str(src))
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
        if not safe:
            safe = uuid.uuid4().hex
        dst = self.artifacts_dir(job_id) / safe
        shutil.copy2(src, dst)
        return Artifact(name=name, path=str(dst))


@dataclass(frozen=True)
class PipelineContext:
    job: JobState
    store: JobCheckpointStore
    logger: Callable[[str], None] = print


class PipelineStep:
    name: str

    def run(self, ctx: PipelineContext, **kwargs: Any) -> StepResult:  # pragma: no cover
        raise NotImplementedError


def require_dependency(module: str, install_hint: str | None = None) -> Any:
    try:
        return __import__(module)
    except Exception as e:  # noqa: BLE001
        hint = f" Install: {install_hint}" if install_hint else ""
        raise DependencyNotAvailable(f"Missing optional dependency '{module}'.{hint}") from e


@contextlib.contextmanager
def job_runner(store: JobCheckpointStore, state: JobState, logger: Callable[[str], None] = print) -> Iterator[JobState]:
    state.status = "running"
    state.updated_at = time.time()
    store.save_state(state)
    try:
        yield state
    except Exception as e:  # noqa: BLE001
        state.status = "failed"
        state.error = f"{type(e).__name__}: {e}"
        state.updated_at = time.time()
        store.save_state(state)
        raise
    else:
        state.status = "done"
        state.updated_at = time.time()
        store.save_state(state)


class FileQueue:
    """A tiny filesystem queue.

    Jobs are represented as directories within:
      root/pending/<job_id>
      root/running/<job_id>
      root/done/<job_id>
      root/failed/<job_id>

    The actual job artifacts/state live in a separate JobCheckpointStore; this queue only tracks IDs.
    """

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)
        self.pending_dir = self.root_dir / "pending"
        self.running_dir = self.root_dir / "running"
        self.done_dir = self.root_dir / "done"
        self.failed_dir = self.root_dir / "failed"
        for d in (self.pending_dir, self.running_dir, self.done_dir, self.failed_dir):
            d.mkdir(parents=True, exist_ok=True)

    def enqueue(self, job_id: str) -> None:
        (self.pending_dir / job_id).mkdir(exist_ok=False)

    def _move(self, src_dir: Path, dst_dir: Path, job_id: str) -> None:
        src = src_dir / job_id
        dst = dst_dir / job_id
        if not src.exists():
            raise FileNotFoundError(str(src))
        src.replace(dst)

    def take_next(self) -> str | None:
        items = sorted([p.name for p in self.pending_dir.iterdir() if p.is_dir()])
        if not items:
            return None
        job_id = items[0]
        self._move(self.pending_dir, self.running_dir, job_id)
        return job_id

    def mark_done(self, job_id: str) -> None:
        self._move(self.running_dir, self.done_dir, job_id)

    def mark_failed(self, job_id: str) -> None:
        self._move(self.running_dir, self.failed_dir, job_id)


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}
