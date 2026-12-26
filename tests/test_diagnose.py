"""The plateau diagnostic: block sampling, the fixed reading rules, and an end-to-end run on the synthetic Sun."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import tiny_cfg

from flarenet import orchestration as orch
from flarenet.gbm6h import diagnose as D
from flarenet.pipelines.training.checkpoint import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnose_6h  # noqa: E402


def test_block_sample_keeps_whole_blocks_and_is_never_empty():
    idx = pd.date_range("2024-01-01", periods=24 * 30, freq="h", tz="UTC")
    block = np.floor(np.asarray((idx - idx.min()) / pd.Timedelta(hours=72))).astype(int)
    assert len(D._block_sample(idx, 1.0, 72, np.random.default_rng(0))) == len(idx)
    pos = D._block_sample(idx, 0.5, 72, np.random.default_rng(3))
    assert 0 < len(pos) < len(idx)
    for b in np.unique(block[pos]):  # a chosen block is there in full, an unchosen one not at all
        assert (block == b).sum() == np.isin(np.flatnonzero(block == b), pos).sum()
    again = D._block_sample(idx, 0.5, 72, np.random.default_rng(3))
    assert np.array_equal(pos, again)
    assert len(D._block_sample(idx, 1e-9, 72, np.random.default_rng(0))) > 0


def _rep(curve_full, curve_part, simpler=0.0, flexible=0.0, train_auc=0.99):
    prim = "goes18_test"
    cap = {"default": {prim: 0.80, "validation": 0.70}}
    cap["simpler"] = {prim: 0.80 + simpler, "validation": 0.70 + simpler}
    cap["more flexible"] = {prim: 0.80 + flexible, "validation": 0.70 + flexible}
    return {
        "primary": prim, "fractions": [0.75, 1.0],
        "gap": [
            {"dataset": D.TRAIN_NAME, "auc_cnn": train_auc, "auc_gbm": 1.0, "auc_persistence": 0.7},
            {"dataset": "validation", "auc_cnn": 0.70, "auc_gbm": 0.71, "auc_persistence": 0.66},
            {"dataset": prim, "auc_cnn": 0.81, "auc_gbm": 0.83, "auc_persistence": 0.77},
        ],
        "learning_curve": {
            "0.75": {prim: {"mean": curve_part, "sd": 0.001, "n": 3}},
            "1.0": {prim: {"mean": curve_full, "sd": 0.0, "n": 1}},
        },
        "capacity": cap,
        "quiet_sun": [{"dataset": prim, "band": "below C1", "share_of_flare_windows": 0.31,
                       "auc_cnn": 0.62, "auc_gbm": 0.64}],
    }  # fmt: skip


def test_readings_follow_the_fixed_rules():
    flat = " ".join(D.readings(_rep(0.801, 0.800)))
    assert "flat within noise" in flat and "no measurable difference" in flat
    assert "31%" in flat and "0.620" in flat
    rising = " ".join(D.readings(_rep(0.830, 0.800)))
    assert "still rising" in rising
    falling = " ".join(D.readings(_rep(0.790, 0.800)))
    assert "made it worse" in falling
    over = " ".join(D.readings(_rep(0.80, 0.80, simpler=+0.01)))
    assert "over-flexible" in over
    worse = " ".join(D.readings(_rep(0.80, 0.80, simpler=-0.01, flexible=+0.01)))
    assert "not causing an overfit" in worse and "may under-fit" in worse
    assert "difference 0.180, large" in " ".join(D.readings(_rep(0.8, 0.8)))
    assert "difference 0.290, large" in " ".join(D.readings(_rep(0.8, 0.8)))
    assert "small" in " ".join(D.readings(_rep(0.8, 0.8, train_auc=0.83)))


def test_the_script_refuses_a_missing_checkpoint_and_bad_fractions(tmp_path, capsys):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "noaa_all_chrono.yaml"
    assert diagnose_6h.main(["-c", str(cfg), "--checkpoint", str(tmp_path / "none.pt")]) == 2
    assert "No checkpoint" in capsys.readouterr().out
    (tmp_path / "x.pt").write_bytes(b"x")
    for bad in ("0,0.5", "0.5,1.5", ","):
        assert (
            diagnose_6h.main(
                ["-c", str(cfg), "--checkpoint", str(tmp_path / "x.pt"), "--fractions", bad]
            )
            == 2
        )


@pytest.mark.slow
def test_diagnose_end_to_end_on_the_synthetic_sun(tmp_path):
    cfg = tiny_cfg(tmp_path, epochs=2)
    cfg.data.split = "chrono"
    cfg.data.train_frac, cfg.data.val_frac = 0.6, 0.2
    cfg.training.calibrate = "platt"
    cfg.sources[0].params = {"n_days": 150}
    cfg.validate()
    orch.run_all(cfg)
    lm = load_checkpoint(cfg.run_dir / "checkpoint.pt", "cpu")
    ctx = orch.run_features(cfg)
    out = tmp_path / "diag"
    before = {p for p in Path(cfg.paths.runs_dir).rglob("*") if p.is_file()}
    rep = D.diagnose(cfg, ctx.state["splits"], ctx.state["bundles"], lm, torch.device("cpu"), out,
                     fractions=(0.5, 1.0), n_seeds=2, min_positives=3)  # fmt: skip
    assert (out / "diagnose_6h.md").exists() and (out / "diagnose_6h.json").exists()
    on_disk = json.loads((out / "diagnose_6h.json").read_text())
    assert on_disk["primary"] == rep["primary"]
    names = [r["dataset"] for r in rep["gap"]]
    assert names[0] == D.TRAIN_NAME and "validation" in names
    for r in rep["gap"]:
        assert 0 <= r["base_rate"] <= 1
        for k in ("auc_cnn", "auc_gbm", "auc_persistence"):
            assert np.isnan(r[k]) or 0 <= r[k] <= 1
    assert rep["train_windows"] > 0 and set(rep["learning_curve"]) == {"0.5", "1.0"}
    assert set(rep["capacity"]) == {"simpler", "default", "more flexible"}
    full = rep["learning_curve"]["1.0"][rep["primary"]]
    assert full["n"] == 1 and full["mean"] == pytest.approx(
        rep["capacity"]["default"][rep["primary"]]
    )
    assert rep["readings"] and "Persistence" in " ".join(rep["readings"])
    assert "Reading" in (out / "diagnose_6h.md").read_text()
    after = {p for p in Path(cfg.paths.runs_dir).rglob("*") if p.is_file()}
    assert before == after  # `out` is outside the runs folder here; nothing else was written
