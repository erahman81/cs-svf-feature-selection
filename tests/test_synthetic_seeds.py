"""Audit item 1 (Nov 6, 2026): synthetic cell seeds must not collide."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cssvf.synthetic import grid_cells  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402


def _nonlinear():
    return [dict(delta=d, K=K, ir=ir, n_noise=nn, rep=r) for d in (0.75, 1.0) for K in (3, 6, 10)
            for ir in (1, 10, 50, 200) for nn in (20, 200) for r in range(5)]


def test_no_collisions_across_all_synthetic_cells():
    lin = [cell_seed(c["delta"], c["K"], c["ir"], c["n_noise"], c["rep"]) for c in grid_cells(False)]
    nl = [cell_seed(c["delta"], c["K"], c["ir"], c["n_noise"], c["rep"], "nonlinear") for c in _nonlinear()]
    assert len(set(lin)) == len(lin) == 540
    assert len(set(nl)) == len(nl) == 240
    assert not set(lin) & set(nl)
    assert all(0 <= s < 2**31 for s in lin + nl)


def test_seed_is_deterministic_and_ignores_sign_flip():
    a = [c for c in grid_cells(False)][:5]
    b = [c for c in grid_cells(True)][:5]
    for x, y in zip(a, b):
        assert cell_seed(x["delta"], x["K"], x["ir"], x["n_noise"], x["rep"]) == \
               cell_seed(y["delta"], y["K"], y["ir"], y["n_noise"], y["rep"])
