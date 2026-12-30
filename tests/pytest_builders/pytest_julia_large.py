"""
Julia builder, MTK backend: large models.

Above ``JuliaSectionBuilder.LARGE_MODEL_EQUATIONS`` scalar equations a model
is large, and the translation keeps mtkcompile and the compiler from working
through what doesn't change:

- auxiliaries computed from data alone (matrices of historic data, an
  identity matrix) are constants, computed once when the model is loaded;
- a chain of IF THEN ELSE on the time over the slices of such a constant (a
  matrix for each year) is one call of a function of the time;
- the model's functions are compiled without optimization, with a
  ModelingToolkit that has ``CompilerOptions``.

In every model, ``run_model()`` starts from the problem's initial values
(evaluating their formulas again compiles functions: hours in a large model),
and evaluates them again only when data files are read for the run.

The tests lower the threshold to make a small model large.
"""
import json
import subprocess
import warnings

import numpy as np
import pytest

from pysd.builders.julia.julia_model_builder import (
    JuliaSectionBuilder, _fold_form, _rewrite_chains, _top_level)
from tests.pytest_builders.pytest_julia_ticks import _require_julia

# a table of historic data for each year, an auxiliary computed from it, a
# chain of IF THEN ELSE that picks the year's row, and a fixed delay (recorded
# at the ticks through observed functions)
MODEL = """{UTF-8}
year: y1, y2, y3, y4
	~
	~		|

sector: A, B
	~
	~		|

hist[year, sector] = GET DIRECT CONSTANTS('hist.csv', ',', 'B2')
	~	Dmnl
	~		|

scaled[year, sector] = hist[year, sector] * 2
	~	Dmnl
	~		|

current[sector] = IF THEN ELSE(Time >= 2003, scaled[y4, sector],
	IF THEN ELSE(Time >= 2002, scaled[y3, sector],
	IF THEN ELSE(Time >= 2001, scaled[y2, sector], scaled[y1, sector])))
	~	Dmnl
	~		|

total = INTEG(current[A] + current[B], 0)
	~	Dmnl
	~		|

delayed = DELAY FIXED(total, 1, 0)
	~	Dmnl
	~		|

INITIAL TIME = 2000
	~	Year
	~		|

FINAL TIME = 2005
	~	Year
	~		|

TIME STEP = 0.5
	~	Year
	~		|

SAVEPER = TIME STEP
	~	Year
	~		|
"""

HIST = "year,A,B\ny1,1,10\ny2,2,20\ny3,3,30\ny4,4,40\n"


def _translate(tmp_path, name="model"):
    from pysd import translate_to_julia
    folder = tmp_path / name
    folder.mkdir()
    (folder / "hist.csv").write_text(HIST, encoding="utf-8")
    path = folder / f"{name}.mdl"
    path.write_text(MODEL, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jl = translate_to_julia(path, backend="mtk")
    return jl, jl.read_text(encoding="utf-8")


@pytest.fixture
def large(monkeypatch):
    monkeypatch.setattr(JuliaSectionBuilder, "LARGE_MODEL_EQUATIONS", 0)


# --- what the translation writes ---------------------------------------------

def test_a_small_model_keeps_its_variables(tmp_path):
    _, code = _translate(tmp_path)
    assert "@variables scaled(t)[1:N_YEAR, 1:N_SECTOR]" in code
    assert "const scaled" not in code
    assert "_pysd_first_reached" not in code and "pysd_ifelse((" in code
    assert "_compile_options" not in code
    assert "build_initializeprob = false)" in code


def test_data_auxiliaries_become_constants(tmp_path, large):
    _, code = _translate(tmp_path)
    assert "const scaled = pysd_safe([(hist[_i0, _i1] * 2.0) for _i0 in 1:N_YEAR, _i1 in 1:N_SECTOR])" in code
    assert "@variables scaled" not in code and "scaled[_i0, _i1] ~" not in code
    # after the data it is computed from
    assert code.index("const hist =") < code.index("const scaled =")
    # what changes with the time stays a variable
    assert "@variables current(t)[1:N_SECTOR]" in code


def test_a_chain_over_a_constant_is_one_call(tmp_path, large):
    _, code = _translate(tmp_path)
    assert ("_scaled_at_1(T, i1::Integer) = scaled[_pysd_first_reached("
            "T, (2003.0, 2002.0, 2001.0,), (4, 3, 2,), 1), i1]") in code
    assert "@register_symbolic _scaled_at_1(T, i1::Integer)" in code
    assert "[current[_i0] ~ _scaled_at_1(pysd_tick_time(_ticks, t), _i0) for _i0 in 1:N_SECTOR]..." in code
    assert "pysd_ifelse" not in code.split("eqs = Equation[")[1].split("\n]\n")[0]
    # the function after the constant it reads
    assert code.index("const scaled =") < code.index("_scaled_at_1(T,")


def test_a_large_model_compiles_without_optimizing(tmp_path, large):
    _, code = _translate(tmp_path)
    assert "const _compile_options = isdefined(ModelingToolkit, :CompilerOptions) ?" in code
    assert "CompilerOptions(optlevel = 0, infer = false)" in code
    assert "prob = ODEProblem(sys, u0_full, tspan; build_initializeprob = false, _compile_options...)" in code
    # the ticks' observed values too
    assert "const _ticked = _observed_function([" in code
    assert "SymbolicIndexingInterface.observed(sys, [" not in code


def test_external_constants_have_their_units_above(tmp_path):
    _, code = _translate(tmp_path)
    assert "# units: Dmnl\nconst hist = " in code


def test_run_model_starts_from_the_problems_initial_values(tmp_path):
    _, code = _translate(tmp_path)
    assert "function run_model(; u0=nothing, " in code
    assert "prob_local = u0 === nothing ? remake(prob; tspan=tspan, " in code


def test_data_files_of_a_run_evaluate_the_initial_values_again():
    from tests.pytest_builders.pytest_julia import _section_builder_from_elements
    sb = _section_builder_from_elements([])
    sb._tab_data_entries = [("x", "x.tab")]
    code = sb._run_function()
    assert "tab_data_files=String[]" in code
    assert ("u0 === nothing && !(isempty(tab_data_files) && isempty(nc_data_files)) "
            "&& (u0 = u0_full)") in code


def test_the_equation_count_leaves_the_sums_inside_out():
    from tests.pytest_builders.pytest_julia import _section_builder_from_elements
    sb = _section_builder_from_elements([])
    sb._subs_sizes = {"year": 4, "sector": 2}
    sb.built_elements = {
        "a": (["[a[_i0, _i1] ~ 1.0 for _i0 in 1:N_YEAR, _i1 in 1:N_SECTOR]..."], False),
        "b": (["b ~ pysd_sum(a[_ii0, 1] for _ii0 in 1:N_YEAR)", "# a comment"], False),
    }
    assert sb._equation_count() == 4 * 2 + 1


# --- the forms folded and rewritten -------------------------------------------

def test_fold_form():
    scalar = _fold_form("x ~ (a + pysd_sum(b[_i] for _i in 1:N_B))", "x", None)
    assert scalar[0] == "(a + pysd_sum(b[_i] for _i in 1:N_B))" and scalar[1] == ""
    assert {"a", "b", "pysd_sum", "N_B"} <= scalar[2]
    expr, clause, names = _fold_form(
        "[m[_i0, _i1] ~ pysd_ifelse((_i0 == _i1), 1.0, 0.0) for _i0 in 1:N_A, _i1 in 1:N_B]...",
        "m", "1:N_A, 1:N_B")
    assert clause == "_i0 in 1:N_A, _i1 in 1:N_B" and names == {"pysd_ifelse"}
    # names in strings don't count
    assert "secret" not in _fold_form('x ~ f("secret")', "x", None)[2]
    # not the whole variable, or not in its order: not folded
    assert _fold_form("[m[_i0, 1] ~ 1.0 for _i0 in 1:N_A]...", "m", "1:N_A, 1:N_B") is None
    assert _fold_form("[m[_i1, _i0] ~ 1.0 for _i0 in 1:N_A, _i1 in 1:N_B]...", "m",
                      "1:N_A, 1:N_B") is None
    assert _fold_form("[m[_i0] ~ 1.0 for _i0 in 1:N_A]...", "m", "1:N_B") is None
    assert _fold_form("y ~ 1.0", "x", None) is None


def _chain(t, slices, last):
    expr = last
    for c, k in reversed(slices):
        expr = f"pysd_ifelse(({t} >= {c}), A[{k}, _i0, _i1], {expr})"
    return expr


def test_rewrite_chains():
    T = "pysd_tick_time(_ticks, t)"
    eq = f"[x[_i0, _i1] ~ (2 * {_chain(T, [(2009.0, 15), (2008.0, 14), (2007.0, 13)], 'A[1, _i0, _i1]')}) for _i0 in 1:N, _i1 in 1:N]..."
    shapes = {}
    out = _rewrite_chains(eq, {"A"}, shapes)
    assert out == f"[x[_i0, _i1] ~ (2 * _A_at_1({T}, _i0, _i1)) for _i0 in 1:N, _i1 in 1:N]..."
    assert shapes == {("A", ("2009.0", "2008.0", "2007.0"), (15, 14, 13), 1, 2): "_A_at_1"}
    # the same chain again: the same function
    assert _rewrite_chains(eq, {"A"}, shapes) == out and len(shapes) == 1
    # not a constant, too short, or another time: as written
    assert _rewrite_chains(eq, set(), {}) == eq
    short = _chain(T, [(2009.0, 15), (2008.0, 14)], "A[1, _i0, _i1]")
    assert _rewrite_chains(short, {"A"}, {}) == short
    mixed = _chain(T, [(2009.0, 15), (2008.0, 14)], "A[1, _i0, _i1]").replace(
        "A[14, _i0, _i1]", "B[14, _i0, _i1]")
    assert _rewrite_chains(mixed, {"A", "B"}, {}) == mixed
    other = f"pysd_ifelse((t >= 1.0), A[3, _i0, _i1], {_chain(T, [(2.0, 2), (1.5, 4)], 'A[1, _i0, _i1]')})"
    assert _rewrite_chains(other, {"A"}, {}) == other


def test_top_level():
    assert _top_level('f(a, b), "x, y", c', ", ") == [7, 15]


# --- in Julia --------------------------------------------------------------------

@pytest.mark.julia
def test_a_folded_model_runs_as_the_plain_one(tmp_path, monkeypatch):
    _require_julia("mtk")
    plain, _ = _translate(tmp_path, "plain")
    monkeypatch.setattr(JuliaSectionBuilder, "LARGE_MODEL_EQUATIONS", 0)
    folded, code = _translate(tmp_path, "folded")
    assert "const scaled" in code
    script = f"""
module Plain include({json.dumps(str(plain))}) end
module Folded include({json.dumps(str(folded))}) end
show_series(label, xs) = println("@", label, "=", join(xs, ","))
for (label, m) in (("plain", Plain), ("folded", Folded))
    sol = m.run_model()
    show_series(label * ":total", sol[m.total])
    show_series(label * ":current1", sol[m.current[1]])
    show_series(label * ":current2", sol[m.current[2]])
    show_series(label * ":delayed", sol[m.delayed])
    # other initial values, as before
    again = m.run_model(u0 = m.u0_full)
    show_series(label * ":again", again[m.total])
end
show_series("scaled", vec(Folded.scaled))
"""
    path = tmp_path / "run.jl"
    path.write_text(script, encoding="utf-8")
    run = subprocess.run(["julia", "--startup-file=no", str(path)],
                         capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    out = {}
    for line in run.stdout.splitlines():
        if line.startswith("@"):
            name, values = line[1:].split("=", 1)
            out[name] = np.array([float(x) for x in values.split(",")])
    for n in ("total", "current1", "current2", "delayed", "again"):
        np.testing.assert_array_equal(out[f"folded:{n}"], out[f"plain:{n}"])
    np.testing.assert_array_equal(out["plain:again"], out["plain:total"])
    # the year's row, from 2000 by half years: y1 until 2001, then y2, y3, y4
    np.testing.assert_array_equal(
        out["plain:current1"], 2.0 * np.array([1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4]))
    np.testing.assert_array_equal(out["scaled"], 2.0 * np.array([1, 2, 3, 4, 10, 20, 30, 40]))
