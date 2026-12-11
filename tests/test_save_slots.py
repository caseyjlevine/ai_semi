"""Day saves rewrite two slots in place (the VM disk has no TRIM, so
each new save file grew the Mac's copy of the disk for good: 5.9 GB in 43 minutes)."""

from __future__ import annotations

import json
import os
import pickle
import threading
from pathlib import Path

from ai_semi import saves


def line(path: str) -> None:
    Path(path).write_bytes(b"fab")


def state(loop: int) -> dict:
    return {"loop": loop, "blob": os.urandom(1 << 20)}  # a megabyte of arm state


class Dies:
    """Ends the process partway through pickling a save: a kill mid-write."""

    def __reduce__(self):
        os._exit(9)


def test_each_save_rewrites_the_older_slots_state_file_in_place(tmp_path):
    arm = tmp_path / "human"
    arm.mkdir()
    one = saves.write(arm, 24.0, state(1), line, {"events": 1, "rows": 1})
    two = saves.write(arm, 48.0, state(2), line, {"events": 2, "rows": 2})
    assert (one.name, two.name) == saves.SLOTS
    before = (one / saves.STATE).stat()
    three = saves.write(arm, 72.0, state(3), line, {"events": 3, "rows": 3})
    after = (three / saves.STATE).stat()
    assert three == one and after.st_ino == before.st_ino  # the same file, rewritten
    assert after.st_blocks <= before.st_blocks
    assert saves.latest(arm) == three and saves.hour(three) == 72.0
    assert saves.read(three)["loop"] == 3 and saves.read(two)["loop"] == 2
    assert saves.read(three)["events"] == 3
    assert (three / saves.LINE).read_bytes() == b"fab"


def test_a_kill_while_a_slot_is_rewritten_leaves_the_other_slot_the_latest(tmp_path):
    arm = tmp_path / "human"
    arm.mkdir()
    one = saves.write(arm, 24.0, state(1), line, {"events": 1, "rows": 1})
    two = saves.write(arm, 48.0, state(2), line, {"events": 2, "rows": 2})
    pid = os.fork()
    if pid == 0:  # killed while it rewrites the older slot
        torn = {"blob": os.urandom(1 << 20), "end": Dies()}
        saves.write(arm, 72.0, torn, line, {"events": 3, "rows": 3})
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 9
    assert saves.latest(arm) == two and saves.read(two)["loop"] == 2
    again = saves.write(arm, 72.0, state(3), line, {"events": 3, "rows": 3})
    assert again == one and saves.latest(arm) == again
    assert saves.read(again)["loop"] == 3


def test_a_save_of_the_older_form_still_resumes_and_goes_once_a_slot_is_whole(
    tmp_path,
):
    arm = tmp_path / "agents"
    old = arm / saves.SAVES / "2040.1158"  # one folder per save, as job B has today
    (old / "sealed").mkdir(parents=True)
    (old / saves.STATE).write_bytes(pickle.dumps({"loop": 1}))
    facts = {"events": 4, "rows": 5, "at_h": 2040.1158, "files": {}}
    (old / saves.FACTS).write_text(json.dumps(facts))
    (old / saves.LINE).write_bytes(b"fab")
    (arm / saves.SAVES / ".tmp-2064.0000-77").mkdir()  # a half-written one of that form
    assert saves.latest(arm) == old and saves.hour(old) == 2040.1158
    assert saves.read(old)["loop"] == 1 and saves.read(old)["rows"] == 5
    new = saves.write(arm, 2064.0, {"loop": 2}, line, {"events": 6, "rows": 7})
    assert new.name in saves.SLOTS and saves.latest(arm) == new
    assert [p.name for p in (arm / saves.SAVES).iterdir()] == [new.name]
    assert saves.mark_stopped(tmp_path, ["agents"], "code") == {"agents": 2064.0}


def test_a_save_waits_for_the_one_before_to_be_made_whole(tmp_path):
    arm = tmp_path / "agents"  # a forked arm: the job's process publishes its saves
    arm.mkdir()
    one = saves.write(arm, 24.0, state(1), line, {"events": 1, "rows": 1})
    two = saves.prepare(arm, 48.0, state(2), line, {"events": 2, "rows": 2})
    later = threading.Timer(0.5, saves.publish, [two])
    later.start()
    three = saves.prepare(arm, 72.0, state(3), line, {"events": 3, "rows": 3})
    later.join()
    assert three == one and saves.latest(arm) == two and saves.hour(two) == 48.0
    assert saves.publish(three) == saves.latest(arm) and saves.hour(three) == 72.0
