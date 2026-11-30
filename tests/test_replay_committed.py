"""The published Phase 4 run must replay from the committed cache, with no API key.

Guards against code or dependency changes that would silently change the prompts (and so
the cache keys) of the committed results. delivery seed 0, llm_select/named, run 0 includes
a tool-argument error message, which depends on the pinned pydantic version.
"""

from pathlib import Path

import pandas as pd
import pytest

from tree_surgery.arms import build_context, get_arm
from tree_surgery.config import REPO_ROOT, load_config
from tree_surgery.llm_client import CachedClient
from tree_surgery.runner import score_output

RESULTS = REPO_ROOT / "results" / "phase4_run0" / "results.csv"
CACHE = REPO_ROOT / "llm_cache" / "deepseek_deepseek-v4.1-flash.jsonl"
pytestmark = pytest.mark.skipif(not (RESULTS.exists() and CACHE.exists()), reason="no committed Phase 4 run")


@pytest.mark.parametrize("arm,variant", [("llm_select", "named"), ("llm_direct", "anon")])
def test_committed_run_replays(delivery, arm, variant):
    data, booster = delivery  # delivery, seeds 0 and 1 (both in run 0)
    cfg = load_config()
    client = CachedClient(None, cfg["llm"]["models"]["cheap"], "replay", CACHE.parent)
    out = get_arm(arm, client, variant, 0).run(build_context(data, booster, cfg))
    ref = pd.read_csv(RESULTS)
    ref = ref[(ref.dataset == "delivery") & (ref.seed == data.seed) & (ref.arm == arm) & (ref.variant == variant)
              & (ref.run == 0)].iloc[0]
    got = score_output(out, data)
    assert got["test_rmse"] == pytest.approx(ref.test_rmse, abs=1e-12)
    assert out.info["llm_tokens_in"] == ref.llm_tokens_in and out.info["llm_billed_usd"] == 0
