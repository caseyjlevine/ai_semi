"""Build the WM2 test fixtures from the archived simulator (run once).

The standalone WM2 tests read fixed released tables instead of running a simulator.
These are the episodes the archived WM2 tests simulated (same seeds, scenarios and
lengths), saved with only the sources WM2 reads, plus the archived configs' values
the tests used. Needs the archived code on the path, in a copy whose ``data/fitted``
is the input data's (the archive has no data folder, and it is never edited). ARCHIVE
and DATA are ``local.toml``'s ``archive`` and ``data``; run from the repo:

    cp -r ARCHIVE/v5_code_53f8d3ac30a2/{src,configs} VIEW/ && mkdir VIEW/data
    ln -s DATA/fitted VIEW/data/fitted
    PYTHONPATH=VIEW/src:src python src/wm2/tests/make_fixtures.py lfs/wm2_fixtures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ai_semi.episodes import released_tables
from ai_semi.harness import build_sim, run_episode
from ai_semi.seeds import load_pools
from ai_semi.sim.config import load_config
from ai_semi.world.fit import load_wm_config
from wm2.tables import SOURCES

# (seed, scenario, days): test_wm2_data, test_wm2_model, test_wm2_online.
EPISODES = [
    (7001, "single_bad_chamber", 14),
    (7002, "none", 14),
    (7301, "single_bad_chamber", 21),
    (7302, "none", 21),
    (7311, "single_bad_chamber", 21),
]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    for seed, scenario, days in EPISODES:
        config = load_config(overrides={"episode": {"days": days}})
        sim, schedule = build_sim(config, seed, scenario)
        run_episode(sim, schedule)
        tables = released_tables(sim)
        folder = out / f"{seed}_{scenario}_{days}d"
        folder.mkdir()
        for source in SOURCES:
            tables[source].to_parquet(folder / f"{source}.parquet")
        print(folder, {s: len(tables[s]) for s in SOURCES}, flush=True)
    sim_config = load_config()
    configs = {
        "sim_spec": sim_config["spec"],
        "sim_products": sim_config["products"],
        "pools": load_pools()["pools"],
        "wm_pool": load_wm_config()["pool"],
    }
    (out / "configs.json").write_text(json.dumps(configs, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
