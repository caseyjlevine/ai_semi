"""The kept store stays small (block 5's agents/kept held 9.2 GB of
whole table snapshots, with the shared folder 98% full): a call keeps only the views
it read, blobs are kept compressed, and an older store of raw blobs still reruns."""

from __future__ import annotations

import json
import pickle

import pandas as pd
from test_kept import make, records

from ai_semi.agents import kept, rerun
from ai_semi.agents.sandbox import VIEWS

ALL = set(VIEWS)
PROBES = {  # a call's code -> the views it reads
    "print(sorted(tables), len(tables), 'film' in tables)": set(),  # names only
    "print(len(tables['sensor']), len(tables.get('film')))": {"sensor", "film"},
    "print(sum(len(t) for t in tables.values()))": ALL,
    "print(len(dict(tables)['sensor']))": ALL,
    "print(len({**tables}['sensor']))": ALL,
    "print(len(tables.copy()['sensor']), len((tables | {})['film']))": ALL,
    "print(len(pd.concat({k: tables[k] for k in ['sensor']})))": {"sensor"},
    "import os\nos._exit(3)": ALL,  # no reply, so what it read is unknown: all
}


def test_a_call_keeps_only_the_views_it_reads_and_reruns_seeing_every_name(tmp_path):
    method = make(tmp_path, ["model_claims"])
    try:
        for code in PROBES:
            method.run_code(code)
    finally:
        method.close()
    got = records(method)
    assert [set(r["inputs"]["tables"]) for r in got] == list(PROBES.values())
    views = [r["inputs"]["views"] for r in got]
    assert all(set(v) == ALL for v in views[:-1]) and views[-1] is None  # no reply
    report = rerun.rerun(method.ctx.folder, tmp_path / "rerun", method.acfg)
    assert report["rerun"] == len(PROBES) and report["mismatched"] == {}


def test_blobs_are_kept_compressed_and_an_older_raw_store_still_reruns(tmp_path):
    method = make(tmp_path, ["model_claims"])
    try:
        method.run_code("open('/tmp/a.txt', 'w').write('first')")
        method.run_code("print(open('/tmp/a.txt').read(), len(tables['sensor']))")
    finally:
        method.close()
    store = method.ctx.folder / "kept"
    blobs = store / "blobs"
    (sha,) = records(method)[1]["inputs"]["tables"].values()
    packed = blobs / f"{sha}{kept.Z}"
    raw = kept.unpack(packed)
    assert packed.stat().st_size < len(raw) and kept.where(blobs, sha) == packed
    assert isinstance(pickle.loads(raw), pd.DataFrame)
    aside = tmp_path / "packed"  # an older store: the same blobs raw, and no "views"
    aside.mkdir()
    for path in sorted(blobs.glob(f"*{kept.Z}")):
        (blobs / path.name.removesuffix(kept.Z)).write_bytes(kept.unpack(path))
        path.rename(aside / path.name)
    lines = [json.loads(line) for line in (store / kept.INDEX).read_text().splitlines()]
    for line in lines:
        line.get("inputs", {}).pop("views", None)
    (store / kept.INDEX).write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert kept.where(blobs, sha) == blobs / sha
    report = rerun.rerun(method.ctx.folder, tmp_path / "rerun", method.acfg)
    assert report["matched"] == ["000001", "000002"] and report["mismatched"] == {}
