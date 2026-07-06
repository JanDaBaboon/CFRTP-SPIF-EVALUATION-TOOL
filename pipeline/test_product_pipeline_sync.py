"""Guards that the Product GUI's pipeline copy stays in sync with the research
pipeline on the behavior that matters for final data collection.

The Product folder ships its own copy of ``spif_evaluator.py`` for the GUI. It
has drifted before (it kept the pre-v0.9.19 sheet-snap gate and the removed
coverage audit while already claiming the new version). These tests fail loudly
if that happens again so a final-batch run cannot silently use the old, wrong
behavior.

Run from the repo root (or the pipeline/ dir):

    python3 -m pytest pipeline/test_product_pipeline_sync.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

import spif_evaluator as RESEARCH


def _load_product_evaluator():
    here = Path(__file__).resolve().parent
    product_eval = here.parent / "Product" / "pipeline" / "spif_evaluator.py"
    spec = importlib.util.spec_from_file_location(
        "product_spif_evaluator", product_eval)
    module = importlib.util.module_from_spec(spec)
    # Register before exec so @dataclass can resolve the module by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PRODUCT = _load_product_evaluator()


# --- sheet-snap defaults match the corrected research behavior --------------

def test_product_sheet_snap_defaults_match_research():
    p = PRODUCT.Config()
    r = RESEARCH.Config()
    for field in (
        "post_icp_sheet_snap_max_ring_flatness_mm",
        "post_icp_sheet_snap_max_abs_mm",
        "post_icp_sheet_snap_max_rmse_increase_mm",
    ):
        assert getattr(p, field) == getattr(r, field), field
    # And the actual values, so a regression in *both* copies still fails.
    assert p.post_icp_sheet_snap_max_ring_flatness_mm == 0.90
    assert p.post_icp_sheet_snap_max_abs_mm == 6.0


def test_product_version_matches_research_version():
    assert PRODUCT.__version__ == RESEARCH.__version__


# --- sheet-snap acceptance uses the ring-flatness gate, not RMSE increase ---

def test_product_sheet_snap_accepts_large_shift_on_flat_sheet():
    # A genuine flat sheet stays trustworthy even when ICP floated an
    # under-formed part several mm up, so the large anchor is applied.
    accepted, reason = PRODUCT.should_accept_sheet_snap(
        candidate_dz=-3.87,
        ring_flatness_mm=0.05,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.90,
    )
    assert accepted
    assert reason == "accepted"


def test_product_sheet_snap_rejects_wall_like_ring():
    accepted, reason = PRODUCT.should_accept_sheet_snap(
        candidate_dz=-1.0,
        ring_flatness_mm=1.6,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.90,
    )
    assert not accepted
    assert reason == "sheet_ring_not_flat"


def test_product_sheet_snap_rejects_gross_shift_even_if_flat():
    accepted, reason = PRODUCT.should_accept_sheet_snap(
        candidate_dz=-9.0,
        ring_flatness_mm=0.05,
        max_abs_dz=6.0,
        max_ring_flatness_mm=0.90,
    )
    assert not accepted
    assert reason == "candidate_shift_too_large"


def test_product_should_accept_sheet_snap_signature_is_ring_flatness():
    # The function must take the ring-flatness arguments, not the old
    # rmse_before / rmse_after pair. This catches a half-applied sync.
    import inspect

    params = list(inspect.signature(PRODUCT.should_accept_sheet_snap).parameters)
    assert params == [
        "candidate_dz",
        "ring_flatness_mm",
        "max_abs_dz",
        "max_ring_flatness_mm",
    ]


if __name__ == "__main__":
    test_product_sheet_snap_defaults_match_research()
    test_product_version_matches_research_version()
    test_product_sheet_snap_accepts_large_shift_on_flat_sheet()
    test_product_sheet_snap_rejects_wall_like_ring()
    test_product_sheet_snap_rejects_gross_shift_even_if_flat()
    test_product_should_accept_sheet_snap_signature_is_ring_flatness()
    print("PASS: product pipeline sync tests")
