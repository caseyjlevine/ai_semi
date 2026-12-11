"""Every plug-in class by its name (the names configs and events use)."""

from __future__ import annotations

from ai_semi.adapters.course_vm import CourseVmAdapter
from ai_semi.adapters.small import (
    BoschAdapter,
    SecomAdapter,
    WaferSortAdapter,
    Wm811kAdapter,
)
from ai_semi.agents.gemini import GeminiLLM
from ai_semi.agents.llm import OllamaLLM, StubLLM
from ai_semi.agents.team import AgentTeam
from ai_semi.agents.tools import (
    Claim,
    Compare,
    LibraryTool,
    RequestMetrology,
    Review,
    RunPython,
    SetThreshold,
    WorldModel,
)
from ai_semi.engineer import Engineer
from ai_semi.explorer import ExplorerExport
from ai_semi.fab.line import FabLine
from ai_semi.fab.process import Scheduled, SourceProcess
from ai_semi.interfaces import Plugin
from ai_semi.methods.commonality import Commonality
from ai_semi.methods.fixed_script import FixedScript
from ai_semi.methods.human import Human
from ai_semi.methods.spc import SPC, StatusQuo
from ai_semi.rankers import ThroughputRanker
from ai_semi.wm2_ranker import WM2Ranker

CLASSES: tuple[type[Plugin], ...] = (
    CourseVmAdapter,
    BoschAdapter,
    Wm811kAdapter,
    SecomAdapter,
    WaferSortAdapter,
    FabLine,
    SourceProcess,
    Scheduled,
    Engineer,
    ThroughputRanker,
    StatusQuo,
    SPC,
    Commonality,
    FixedScript,
    Human,
    AgentTeam,
    StubLLM,
    OllamaLLM,
    GeminiLLM,
    RunPython,
    Compare,
    Claim,
    Review,
    RequestMetrology,
    SetThreshold,
    WorldModel,
    LibraryTool,
    WM2Ranker,
    ExplorerExport,
)
REGISTRY: dict[str, type[Plugin]] = {cls.name: cls for cls in CLASSES}
if len(REGISTRY) != len(CLASSES):
    raise RuntimeError(f"duplicate plug-in names in {[c.name for c in CLASSES]}")
ADAPTERS = ("course_vm", "bosch", "wm811k", "secom", "wafer_sort")
