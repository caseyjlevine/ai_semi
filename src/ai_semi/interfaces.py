"""Abstract base classes every plug-in subclasses.

A subclass missing an abstract method raises ``TypeError`` when constructed. Every
plug-in logs through ``self.log`` (the run's ``EventLog`` via its ``RunContext``).
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from ai_semi.types import Action, Decision, Reply, Request, Row, Table

if TYPE_CHECKING:
    from ai_semi.context import RunContext

OURS = ("ai_semi", "wm2")  # packages whose restored objects get new attributes


class Plugin(ABC):  # noqa: B024 (a base with defaults only)
    """Common base: a REGISTRY name and the run context the orchestrator binds."""

    name: str = ""
    ctx: RunContext | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Copies and pickles leave the run context behind (it holds open files)."""
        return {k: v for k, v in self.__dict__.items() if k != "ctx"}

    def bind(self, ctx: RunContext) -> None:
        """Attach the run's context (logging, now_h, stores)."""
        self.ctx = ctx

    def log(self, kind: str, /, **data: Any) -> None:
        """Write one event under this plug-in's name (no-op before ``bind``)."""
        if self.ctx is not None:
            self.ctx.log(self.name, kind, **data)


class Adapter(Plugin):
    """Reads one dataset and returns it in the shared table shape."""

    @abstractmethod
    def load(self, cfg: dict[str, Any]) -> Table:
        """Load and preprocess the dataset."""


class Source(Plugin):
    """Where rows come from: the simulated line, a replay, or a real fab."""

    realtime: bool = False  # wall-clock sources are not charged thinking time

    @abstractmethod
    def now_h(self) -> float:
        """Current time, hours."""

    @abstractmethod
    def advance(self, dt_h: float) -> list[Row]:
        """Move ``dt_h`` hours on; return rows newly known (never later ones)."""

    @abstractmethod
    def act(self, action: Action) -> None:
        """Carry out a hold, inspection or metrology request."""

    @abstractmethod
    def finish(self, folder: str) -> dict[str, Any] | None:
        """Write the sealed truth if the source has one; return a summary or None."""

    @property
    def horizon_h(self) -> float:
        """Last hour of the run (infinite for a live source)."""
        return float("inf")

    def entities(self) -> list[dict[str, Any]]:
        """Released entities: ``id``, ``kind`` and ``sister`` (for the page's rows)."""
        return []


class Stateful(Plugin):  # noqa: B024 (a base with defaults only)
    """A plug-in whose state carries into a continued run (methods and rankers).
    State is the instance's attributes by default."""

    runtime: tuple[str, ...] = ()  # attributes rebuilt, not saved (clients, servers)

    def state(self) -> dict[str, Any]:
        """A copy of the plug-in's state for continued runs."""
        skip = {"ctx", *self.runtime}
        return copy.deepcopy({k: v for k, v in self.__dict__.items() if k not in skip})

    def load(self, state: dict[str, Any]) -> None:
        """Restore a saved state. Objects in a save written by older code get the
        attributes today's code adds, as a fresh object has them (block 5, Nov 27)."""
        fresh = dict(self.__dict__)
        self.__dict__.update(copy.deepcopy(state))
        seen: set[int] = set()
        for name in fresh.keys() & state.keys():
            _add_new_attributes(fresh[name], self.__dict__[name], seen)


def _add_new_attributes(fresh: Any, loaded: Any, seen: set[int]) -> None:
    """Give ``loaded`` (restored) and the objects inside it each attribute it lacks
    from ``fresh``, today's object at the same place (dict key, list index, attribute).
    """
    if id(loaded) in seen:
        return
    seen.add(id(loaded))
    if isinstance(fresh, dict) and isinstance(loaded, dict):
        pairs = [(fresh[k], loaded[k]) for k in fresh.keys() & loaded.keys()]
    elif isinstance(fresh, (list, tuple)) and isinstance(loaded, (list, tuple)):
        pairs = list(zip(fresh, loaded, strict=False))
    elif type(fresh) is type(loaded) and type(loaded).__module__.startswith(OURS):
        have = getattr(loaded, "__dict__", None)
        if have is None:
            return
        new = {k: v for k, v in vars(fresh).items() if k not in have}
        pairs = [(v, have[k]) for k, v in vars(fresh).items() if k not in new]
        have.update(new)
    else:
        return
    for fresh_part, loaded_part in pairs:
        _add_new_attributes(fresh_part, loaded_part, seen)


class Method(Stateful):
    """Rows in, a Decision out."""

    @abstractmethod
    def step(self, now_h: float, rows: list[Row]) -> Decision:
        """Take newly known rows; return ranked requests and thinking time."""

    def sent(self, request: Request, request_id: int) -> None:  # noqa: B027 (a hook)
        """The loop handed ``request`` on as ``request_id`` (default: nothing)."""


class Ranker(Stateful):
    """Orders requests by wafers at risk."""

    @abstractmethod
    def rank(self, now_h: float, requests: list[Request], rows: list[Row]) -> list:
        """Return the requests with ``wafers_at_risk`` set, best first."""


class Tool(Plugin):
    """An agent tool: class attributes name, description, params; ``call`` -> text."""

    description: str = ""
    params: dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "call" in cls.__dict__ and not (cls.name and cls.description):
            raise TypeError(f"tool {cls.__name__} needs a name and a description")

    @abstractmethod
    def call(self, args: dict[str, Any], ctx: Any) -> str:
        """Run the tool; return its result as text."""


class LLM(Plugin):
    """A chat model."""

    known: int = 0  # prompt tokens already charged to this conversation (carried)
    tokens: str = ""  # "counted" by the model server, or "estimated"

    @abstractmethod
    def chat(
        self, messages: list[dict], tools: list[dict], options: dict | None = None
    ) -> Reply:
        """One model call (``options`` override the configured ones)."""

    def close(self) -> None:  # noqa: B027 (optional cleanup hook)
        """Release any persistent client or subprocess resources."""


class MaintenancePolicy(Plugin):
    """Decides when a chamber is cleaned (inside the fab line)."""

    @abstractmethod
    def due(self, machine: Any, now_h: float) -> bool:
        """True if ``machine`` should start a wet clean now."""

    @abstractmethod
    def next_interval(self, rng: Any) -> float:
        """Wafers until the next scheduled clean, drawn after each clean."""
