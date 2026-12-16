from pathlib import Path
import numpy as np
import pytest
import yaml
from cellular_energy.model import Network, generate_traffic
from cellular_energy.oracle import maximum_flow_allocation
from cellular_energy.study import scenario_config


@pytest.fixture
def config():
    return yaml.safe_load(Path("configs/default.yaml").read_text())


def test_maximum_flow_hand_calculated_and_inactive_station(config):
    net = Network(config["network"])
    net.group_index = np.array([0, 1, 2])
    net.group_coverage = np.array([[1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]], dtype=bool)
    net.coverage = net.group_coverage.copy()
    demand = np.array([80., 60., 30.])
    value, loads, served = maximum_flow_allocation(net, demand, [True, True, False, False, False, False, False])
    assert value == pytest.approx(140)
    assert loads[2] == 0
    np.testing.assert_allclose(served, [80, 60, 0])
    assert np.all(loads <= 100)


def test_oracle_dominates_greedy_for_seeded_topology_cases(config):
    net = Network(config["network"])
    rng = np.random.default_rng(17)
    for _ in range(15):
        demand = rng.uniform(0, 3, len(net.points))
        active = rng.random(7) < 0.7
        greedy = net.allocate(demand, active)
        optimum, loads, served = maximum_flow_allocation(net, demand, active)
        assert optimum + 1e-7 >= greedy.served.sum()
        assert np.all(loads <= 100 + 1e-7)
        assert np.all(served <= demand + 1e-7)
        assert served.sum() == pytest.approx(optimum)


def test_surge_variants_share_the_same_background(config):
    net = Network(config["network"])
    normal = scenario_config(config, 0)
    surge = scenario_config(config, 1)
    base = generate_traffic(net, normal["traffic"], 5100)
    demand, info = generate_traffic(net, surge["traffic"], 5100, return_metadata=True)
    expected = base.copy()
    expected[info["surge_start"]:info["surge_end"], net.regions == info["surge_region"]] *= 2
    np.testing.assert_array_equal(demand, expected)


def test_study_writes_auditable_results(config, tmp_path):
    import json
    from cellular_energy.study import run_study
    config["traffic"]["steps"] = 16
    study = {"validation_seeds": [7001], "test_seeds": [8001, 8002], "scenarios": {"normal": 0., "surge_100": 1.}, "validation_scenarios": ["normal"], "threshold_candidates": [[0.2, 0.6]], "bootstrap_seed": 1, "bootstrap_samples": 30, "oracle_seed": 2, "oracle_samples": 3}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(study))
    output = tmp_path / "output"
    run_study(config, path, output)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["allocator_audit"]["samples"] == 3
    assert (output / "paired_comparison.png").exists()
    assert len((output / "episode_metrics.csv").read_text().splitlines()) == 9
