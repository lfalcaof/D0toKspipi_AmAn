"""Option files of the experimental effects (kspipi.effects), generator and fit included."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import uproot
import yaml

from kspipi.effects import Effects, OptionError, pipi_variables

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "Fitter"), str(REPO / "Generator")]


@pytest.fixture
def option_file(tmp_path):
    """Writes an option file with known maps: eps = (0.2 | 0.8 in t) and q = 0.3 sign(cos theta)."""
    with uproot.recreate(tmp_path / "maps.root") as f:
        f["time"] = (np.array([1.0, 4.0]), np.array([0.5, 2.0, 8.0]))
        f["asym"] = (np.full((2, 3), 0.3), np.linspace(0, 2, 3), np.linspace(0, 1, 4))

    def write(filename="opt.yaml", **changes):
        options = {"format": 1, "name": "test", "maps_dir": ".", "time_window": [0.5, 8.0],
                   "acceptance": [{"file": "maps.root", "histogram": "time", "axes": ["t"], "normalise": "max"}],
                   "pipi_asymmetry": {"file": "maps.root", "histogram": "asym", "axes": ["m2_pipi", "abs_cos_theta"],
                                      "interpolation": "linear", "sign": "cos_theta"}, **changes}
        path = tmp_path / filename
        path.write_text(yaml.safe_dump({k: v for k, v in options.items() if v is not None}))
        return path
    return write


def test_values(option_file):
    e = Effects.from_file(option_file())
    s_m, s_p = np.array([1.0, 1.0, 1.5, 1.0]), np.array([1.5, 1.5, 1.0, 1.5])
    t = np.array([1.0, 2.0, 7.9, 8.0])
    np.testing.assert_allclose(e.acceptance(s_m, s_p, t), [0.25, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(e.asymmetry(s_m, s_p, t), 0.3 * np.sign(pipi_variables(s_m, s_p)[1]))


@pytest.mark.parametrize("change", [
    {"secondaries": {"fraction": 0.1}}, {"secondaries": {"fraction": 1.0, "extra_time": 1.0}},
    {"secondaries": {"fraction": 0.1, "extra_time": 0.0}}, {"resolution": 0.1}, {"format": 2}, {"frame": "physical"}, {"time_window": [8.0, 0.5]},
    {"maps_dir": "${KSPIPI_NOT_SET}"},
    {"acceptance": [{"file": "missing.root", "histogram": "time", "axes": ["t"]}]},
    {"acceptance": [{"file": "maps.root", "histogram": "nope", "axes": ["t"]}]},
    {"acceptance": [{"file": "maps.root", "histogram": "time", "axes": ["t"]}]},  # values above 1
    {"acceptance": [{"file": "maps.root", "histogram": "time", "axes": ["t", "m2_pipi"]}]},
    {"acceptance": [{"file": "maps.root", "histogram": "time", "axes": ["t"], "normalize": "max"}]},
    {"acceptance": [{"file": "maps.root", "histogram": "time", "axes": ["t"], "md5": "0"}]},
    {"pipi_asymmetry": {"file": "maps.root", "histogram": "asym", "axes": ["m2_pipi", "cos_theta"], "scale": 4}},
    {"acceptance": [{"model": "nope"}]}, {"acceptance": [{"model": "sbi", "normalise": "max"}]},
    {"acceptance": [{"model": "sbi"}], "time_window": [0.1, 8.0]},  # outside the range of the model
])
def test_wrong_options_are_refused(option_file, change):
    with pytest.raises(OptionError):
        Effects.from_file(option_file(**change))


def test_identifiers(option_file):
    ref = Effects.from_file(option_file())
    renamed = Effects.from_file(option_file("b.yaml", name="other", description="x"))
    asym = yaml.safe_load(option_file().read_text())["pipi_asymmetry"]
    partial = Effects.from_file(option_file("c.yaml", pipi_asymmetry={**asym, "scale": 0.5}))
    flat = Effects.from_file(option_file("d.yaml", acceptance=None))
    assert (renamed.acceptance_id, renamed.asymmetry_id) == (ref.acceptance_id, ref.asymmetry_id)
    assert partial.acceptance_id == ref.acceptance_id
    assert partial.asymmetry_id != ref.asymmetry_id
    assert flat.acceptance_id != ref.acceptance_id
    again = Effects.from_metadata(ref.describe())
    assert (again.acceptance_id, again.asymmetry_id) == (ref.acceptance_id, ref.asymmetry_id)


def _generator(path, *extra):
    from generate import Generator, make_parser

    return Generator(make_parser().parse_args(["--outdir", ".", "--effects", str(path), "--batch", "200000",
                                               "--pilot", "200000", *extra]))


def test_two_flavour_toy(option_file):
    """Without mixing the flavour asymmetry at fixed sign(cos theta) is -q (stored frame, both signs)."""
    data, meta = _generator(option_file(), "--tag", "both", "--nevents", "60000").generate(1)
    assert data.shape == (60000, 5)
    assert meta["tag"] == "both"
    assert (data[:, 3] > 0).sum() == meta["n_d0"]
    cos, flav = pipi_variables(data[:, 0], data[:, 1])[1], data[:, 3]
    np.testing.assert_allclose(data[:, 4], flav * 0.3 * np.sign(cos))
    odds = {s: (flav[cos * s > 0] > 0).sum() / (flav[cos * s > 0] < 0).sum() for s in (1, -1)}
    n = min((cos > 0).sum(), (cos < 0).sum())
    # flavours normalised separately: the ratio of the odds does not depend on their yields
    log_ratio = np.log(odds[1] / odds[-1])
    assert abs(log_ratio - 2 * np.log(0.7 / 1.3)) < 5 * np.sqrt(8 / n)
    # flavour-independent part: eps(t > 2) / eps(t < 2) = 4 on top of exp(-t)
    expected = 4 * (np.exp(-2) - np.exp(-8)) / (np.exp(-0.5) - np.exp(-2))
    ratio = (data[:, 2] > 2).sum() / (data[:, 2] < 2).sum()
    assert ratio == pytest.approx(expected, rel=5 * np.sqrt(1 / (data[:, 2] < 2).sum() + 1 / (data[:, 2] > 2).sum()))


def test_secondaries(option_file):
    """Fraction, decay-time spectrum (against the numerical convolution) and unchanged prompt events."""
    n, fraction, extra = 60_000, 0.4, 0.7
    path = option_file("sec.yaml", secondaries={"fraction": fraction, "extra_time": extra})
    args = ("--tag", "both", "--nevents", str(n))
    data, meta = _generator(path, *args).generate(1)
    prompt, _ = _generator(option_file(), *args).generate(1)
    assert data.shape == (n, 7)
    sec = data[:, 5] == 1
    assert sec.sum() == meta["n_secondary"]
    assert abs(sec.mean() - fraction) < 5 * np.sqrt(fraction * (1 - fraction) / n)
    np.testing.assert_array_equal(data[~sec, 2], data[~sec, 6])
    assert np.all(data[sec, 6] < data[sec, 2])
    assert data[sec, 6].min() < 0.5 <= data[sec, 2].min()  # the window applies to the measured time
    assert np.isin(data[~sec, 0], prompt[:, 0]).all()
    q = Effects.from_file(path).asymmetry(data[:, 0], data[:, 1], data[:, 2])
    np.testing.assert_array_equal(data[:, 4], data[:, 3] * q)
    # without mixing: eps(t) times the convolution of exp(-t_D) and exp(-u / T), done numerically
    grid = np.linspace(0, 8, 8001)
    mid = 0.5 * (grid[1:] + grid[:-1])
    conv = np.convolve(np.exp(-mid), np.exp(-mid / extra))[: len(mid)]
    density = conv * np.where(mid < 2, 0.25, 1.0) * (mid > 0.5)
    edges = np.array([0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8])
    expected = np.histogram(mid, edges, weights=density)[0] / density.sum() * sec.sum()
    observed = np.histogram(data[sec, 2], edges)[0]
    assert ((observed - expected) ** 2 / expected).sum() < 30  # 7 degrees of freedom


def test_fit_ignores_secondaries(option_file):
    """Same acceptance and asymmetry identifiers; normalisation samples do not change."""
    ref = Effects.from_file(option_file())
    e = Effects.from_file(option_file("sec.yaml", secondaries={"fraction": 0.1, "extra_time": 1.0}))
    assert (e.acceptance_id, e.asymmetry_id) == (ref.acceptance_id, ref.asymmetry_id)
    assert e.without_secondaries().secondary_fraction == 0
    norm = [_generator(option_file(name, **kw), "--sample", "norm", "--nevents", "1000").generate(1)[0]
            for name, kw in (("a.yaml", {}), ("b.yaml", {"secondaries": {"fraction": 0.1, "extra_time": 1.0}}))]
    np.testing.assert_array_equal(*norm)


def test_generator_refuses_inconsistent_settings(option_file):
    with pytest.raises(SystemExit):
        _generator(option_file())  # asymmetry with a single flavour
    with pytest.raises(SystemExit):
        _generator(option_file(), "--tag", "both", "--acceptance", "sbi")
    with pytest.raises(SystemExit):
        _generator(REPO / "options/flat.yaml", "--tag", "D0bar")
    with pytest.raises(SystemExit):
        _generator(option_file(pipi_asymmetry=None, secondaries={"fraction": 0.1, "extra_time": 1.0}))


def test_campaign_with_option_file(option_file, tmp_path):
    """run_campaign.sh end to end; a normalisation with other effects is refused."""
    path = option_file()
    env = {**os.environ, "OUTPUT_ROOT": str(tmp_path / "out"), "CAMPAIGN": "c", "EFFECTS": str(path), "USE_GPU": "0",
           "SEED_END": "1", "NEVENTS_TOY": "20000", "NEVENTS_NORM": "100000", "NFIT_MIXING": "0", "NNORM_MIXING": "0",
           "RUN_TAG": "a", "CREATE_FITTED_SAMPLE": "1", "NTOYS": "20000", "PYTHON_BIN": sys.executable}

    def run(**changes):
        return subprocess.run(["bash", "run_campaign.sh"], cwd=REPO, env={**env, **changes},
                              capture_output=True, text=True, check=False)
    first = run()
    assert first.returncode == 0, first.stdout + first.stderr
    result = yaml.safe_load((tmp_path / "out/c/fits/a/seed1/fit_result.json").read_text())["mixing"]
    assert result["valid"]
    assert result["pipi_weights"]
    assert (tmp_path / "out/c/fits/a/seed1/projections.png").exists()
    assert result["effects"]["asymmetry_id"] == Effects.from_file(path).asymmetry_id
    flat = option_file("flat.yaml", acceptance=None)
    other = run(NORM_EFFECTS=str(flat), NORM_DIR=str(tmp_path / "flat"), RUN_TAG="b")
    assert other.returncode != 0
    assert "differs from the normalisation sample" in other.stdout + other.stderr


def test_example_without_maps():
    e = Effects.from_file(REPO / "options/flat.yaml")
    assert e.max_asymmetry == 0
    np.testing.assert_array_equal(e.acceptance([1.0, 1.0], [1.5, 1.5], [1.0, 9.0]), [1.0, 0.0])


def test_model_times_map(option_file):
    """A parametric model can be combined with maps."""
    from kspipi.acceptance import Acceptance

    time_map = {"file": "maps.root", "histogram": "time", "axes": ["t"], "normalise": "max"}
    both = Effects.from_file(option_file(acceptance=[{"model": "sbi"}, time_map]))
    model = Effects.from_file(option_file(acceptance=[{"model": "sbi"}]))
    s_m, s_p, t = np.array([1.0, 1.0]), np.array([1.5, 1.5]), np.array([1.0, 3.0])
    np.testing.assert_array_equal(model.acceptance(s_m, s_p, t), Acceptance("sbi")(s_m, s_p, t))
    np.testing.assert_allclose(both.acceptance(s_m, s_p, t), model.acceptance(s_m, s_p, t) * [0.25, 1.0])
    assert both.acceptance_id != model.acceptance_id


@pytest.mark.parametrize("path", sorted((REPO / "options").glob("*.yaml")), ids=lambda p: p.stem)
def test_default_option_files(path):
    e = Effects.from_file(path)
    assert e.name == path.stem
    rng = np.random.default_rng(1)
    s_m, s_p, t = rng.uniform(0.4, 2.9, 20_000), rng.uniform(0.4, 2.9, 20_000), rng.uniform(0.5, 8.0, 20_000)
    eps = e.acceptance(s_m, s_p, t)
    assert eps.min() >= 0 and 0 < eps.max() <= 1
    q = e.asymmetry(s_m, s_p, t)
    assert np.abs(q).max() < 0.02
    np.testing.assert_allclose(e.asymmetry(s_p, s_m, t), -q, atol=1e-15)  # sign of cos theta


def test_custom_example():
    subprocess.run([sys.executable, "examples/make_custom_maps.py"], cwd=REPO, check=True, capture_output=True)
    e = Effects.from_file(REPO / "examples/custom_effects.yaml")
    assert 0 < e.acceptance([1.0], [1.5], [2.0])[0] < 1
    assert e.asymmetry([1.0], [1.5], [2.0])[0] > 0
