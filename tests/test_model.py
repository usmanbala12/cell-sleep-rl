import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env
from cellular_energy.env import CellularEnergyEnv
from cellular_energy.model import ACTIVE, SLEEPING, WAKING, Network, generate_traffic


@pytest.fixture
def config():
    return yaml.safe_load(Path("configs/default.yaml").read_text())


def test_coverage_and_allocation_constraints(config):
    net = Network(config["network"])
    assert net.coverage.any(axis=1).all()
    demand = np.full(len(net.points), 2.0)
    result = net.allocate(demand)
    assert np.all(result.loads <= net.config["capacity_mbps"] + 1e-9)
    assert np.all(result.served <= demand + 1e-9)
    assert result.served.sum() <= 700 + 1e-9
    net.state[:] = SLEEPING
    result = net.allocate(demand)
    assert result.served.sum() == 0
    assert not result.covered.any()


def test_allocation_hand_calculated(config):
    net = Network(config["network"])
    net.group_index = np.array([0, 1, 2])
    net.group_coverage = np.array([[1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]], dtype=bool)
    net.coverage = net.group_coverage.copy()
    net.order = np.array([0, 2, 1])
    result = net.allocate(np.array([80., 60., 30.]), np.array([True, True, True, False, False, False, False]))
    np.testing.assert_allclose(result.loads[:3], [80, 60, 30])
    np.testing.assert_allclose(result.served, [80, 60, 30])
    assert np.all(result.loads[3:] == 0)


def test_wake_delay_dwell_and_energy(config):
    net = Network(config["network"])
    net.state[0], net.dwell[0] = SLEEPING, 0
    demand = np.zeros(len(net.points))
    assert net.apply_action(8, demand) == (0, 0)
    net.dwell[0] = net.config["min_sleep_steps"]
    assert net.apply_action(8, demand) == (1, 0)
    assert net.state[0] == WAKING
    before = net.energy_wh(np.zeros(7), 1)
    expected = (6 * 130 + 150) / 6 + net.config["transition_wh"]
    assert before == pytest.approx(expected)
    net.advance_timers()
    assert net.state[0] == ACTIVE
    assert net.dwell[0] == 0
    assert net.apply_action(1, demand) == (0, 1)


def test_seed_and_gym_interface(config):
    env = CellularEnergyEnv(config)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=3001)
    trace = env.traffic.copy()
    obs2, _ = env.reset(seed=3001)
    np.testing.assert_array_equal(trace, env.traffic)
    np.testing.assert_array_equal(obs, obs2)
    assert not np.array_equal(trace, generate_traffic(env.network, config["traffic"], 3002))


def test_safety_rejects_loss_of_coverage(config):
    net = Network(config["network"])
    net.state[1:] = SLEEPING
    assert net.apply_action(1, np.zeros(len(net.points))) == (0, 1)
    assert net.state[0] == ACTIVE


def test_split_validation_rejects_overlap(config, tmp_path):
    from cellular_energy.cli import load_config
    config["experiment"]["test_seeds"] = config["experiment"]["validation_seeds"][:]
    path = tmp_path / "overlap.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="disjoint"):
        load_config(path)


def test_sleeping_station_cannot_serve_and_current_observation_has_no_future(config):
    env = CellularEnergyEnv(config)
    obs, _ = env.reset(seed=3001)
    env.traffic[1:] *= 10
    np.testing.assert_array_equal(obs, env._observation())
    env.network.state[0] = SLEEPING
    allocation = env.network.allocate(env.traffic[0])
    assert allocation.loads[0] == 0
