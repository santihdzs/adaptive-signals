import numpy as np

from atsc import data, extended, scenarios
from atsc.model import Intersection
from atsc.simulate import Adaptive, simulate


def test_noise_free_detectors_change_nothing():
    sc = scenarios.constant_scenario("c", 0.8)
    _, a = simulate(Adaptive("HC"), sc, 3)
    _, b = simulate(extended.Noisy("HC", 0.0), sc, 3)
    assert a["delay"] == b["delay"]


def test_perfect_forecast_reads_the_true_rate():
    sc = scenarios.constant_scenario("c", 0.8)
    ctrl = extended.Perfect("HC", sc.rates)
    ctrl.reset(Intersection(), 0)
    ctrl.observe({"cycle": 5})
    assert np.allclose(ctrl.a_hat, sc.rates[0] / 3600)


def test_envelope_test_keeps_the_evaluated_residual_weights():
    x0 = Intersection()
    x2 = Intersection(gmax=extended.envelope(2.0))
    ctrl = extended.build({"kind": "adaptive", "algo": "HC", "weights": {}, "gmax_factor": 2.0},
                          scenarios.constant_scenario("c", 0.8))
    ctrl.reset(x2, 0)
    assert ctrl.obj.rmin == tuple(x0.min_red(x0.stage[i]) for i in range(len(x0.names)))
    _, s = simulate(ctrl, scenarios.constant_scenario("c", 0.8), 0, x=x2)
    assert s["delay"] > 0


def test_design_hour_holds_the_analysis_volumes():
    stats = data.demand_statistics(data.load_distrito_tec())
    sc, k = extended.design_scenario(stats)
    av = [data.VISTRO_ANALYSIS_VOLUME[g[0]] for g in data.LANE_GROUPS]
    assert np.allclose(sc.rates[k:k + 4], av)
    peak = scenarios.evaluation_scenarios(stats)[1]
    assert np.allclose(np.delete(sc.rates, range(k, k + 4), 0), np.delete(peak.rates, range(k, k + 4), 0))
