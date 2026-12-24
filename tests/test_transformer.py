"""The transformer must act on the same history it is trained on, and save, load and resume like the others."""
import numpy as np
import pytest
import torch
from test_continue import Toy, die_after, interrupt, learn, same  # noqa: F401 (die_after is a fixture)

from metarl_iccbf.paper.cases import Paper
from metarl_iccbf.recurrent_cleanrl.agent import TransformerActorCritic
from metarl_iccbf.recurrent_cleanrl.ppo import RecurrentPPO
from metarl_iccbf.recurrent_cleanrl.progress import Progress


def run_steps(net, obs, starts):
    """Act one step at a time, as in a rollout. Returns action means and values, (B, L)."""
    a, c = net.initial_states(obs.shape[0], "cpu")
    a, c = tuple(s.double() for s in a), tuple(s.double() for s in c)
    means, values = [], []
    for t in range(obs.shape[1]):
        mean, _, _ = net.deterministic_step(obs[:, t], a, c, starts[:, t])
        _, value, _, a, c = net.step(obs[:, t], a, c, starts[:, t])
        means.append(mean)
        values.append(value)
    return torch.stack(means, 1), torch.stack(values, 1)


@pytest.mark.parametrize("layers, window, context", [(1, 10, 9), (2, 6, 10), (1, 100, 100)])
def test_training_sees_what_acting_saw(layers, window, context):
    """With enough burn-in, PPO's sequence pass gives the rollout's values and action probabilities."""
    torch.manual_seed(0)
    net = TransformerActorCritic(5, 2, tf_d_model=16, tf_layers=layers, tf_heads=4, tf_ffn=32, tf_window=window).double()
    obs = torch.randn(3, context + 57, 5, dtype=torch.float64)
    starts = (torch.rand(3, context + 57) < 0.05).double()
    starts[:, 0] = 1
    starts[1, context + 20] = 1  # an episode ends inside the trained part
    means, values = run_steps(net, obs, starts)
    means, values = means[:, context:], values[:, context:]
    v, logp, _ = net.evaluate_actions(obs[:, context:], means, starts[:, context:], obs[:, :context], starts[:, :context])
    want = torch.distributions.Normal(means, net.log_std.exp()).log_prob(means).sum(-1)
    assert torch.allclose(v, values, atol=1e-12) and torch.allclose(logp, want, atol=1e-12)


def test_memory_is_cleared_between_episodes():
    torch.manual_seed(0)
    net = TransformerActorCritic(5, 2, tf_d_model=16, tf_heads=4, tf_ffn=32, tf_window=10).double()
    obs = torch.randn(1, 12, 5, dtype=torch.float64)
    starts = torch.zeros(1, 12, dtype=torch.float64)
    starts[0, 0] = starts[0, 6] = 1
    means, _ = run_steps(net, obs, starts)
    alone, _ = run_steps(net, obs[:, 6:], starts[:, 6:])
    assert torch.allclose(means[:, 6:], alone, atol=1e-12)


def test_window_longer_than_burn_in_is_refused():
    with pytest.raises(ValueError, match="burn_in"):
        RecurrentPPO(Toy(), model_type="transformer", tf_window=10, burn_in=4, device="cpu", verbose=0)


def model():
    return RecurrentPPO(Toy(), model_type="transformer", tf_d_model=8, tf_heads=2, tf_ffn=8, tf_window=5,
                        net_arch=dict(pi=[8], vf=[8]), n_steps=16, n_epochs=2, batch_size=1, burn_in=4, gamma=0.9,
                        learning_rate=lambda left: 1e-3 * left, seed=0, device="cpu", verbose=0)


def test_save_load_and_continue(tmp_path, die_after):
    first = interrupt(model(), tmp_path, die_after)
    restored = model()
    Progress(restored, str(tmp_path), 160, 0).restore()
    assert same(first.agent.state_dict(), restored.agent.state_dict())
    learn(restored, tmp_path)
    loaded = RecurrentPPO.load(tmp_path / "best_model.zip", device="cpu")
    assert loaded._config["model_type"] == "transformer" and loaded._config["tf_window"] == 5
    obs = np.full((1, 3), 0.1, np.float32)
    first_action, _ = loaded.predict(obs, episode_start=True)
    loaded.predict(obs)
    again, _ = loaded.predict(obs, episode_start=True)
    assert np.array_equal(first_action, again)


def test_old_models_keep_their_settings():
    """Only transformer models store the transformer's settings, so older checkpoints still match."""
    lstm = RecurrentPPO(Toy(), model_type="lstm", hidden_size=8, device="cpu", verbose=0)
    assert not any(k.startswith("tf_") for k in lstm._config)


@pytest.mark.parametrize("name, twin", [("inspection_adv_transformer_ppo", "inspection_adv_mamba2_ppo"),
                                        ("inspection_transformer_ppo", "inspection_mamba2_noise"),
                                        ("inspection_adv_transformer_noise", "inspection_adv_mamba2_noise"),
                                        ("cc_transformer_ppo", "cc_mamba2_ppo"),
                                        ("docking_transformer_ppo", "docking_mamba2_ppo"),
                                        ("docking_adv_transformer_ppo", "docking_adv_mamba2_ppo")])
def test_case_is_mamba2s_training_with_a_transformer(name, twin):
    paper = Paper()
    tf, mamba = paper[name], paper[twin]
    assert (tf.task, tf.algo, tf.noise, tf.filter) == (mamba.task, mamba.algo, mamba.noise, mamba.filter)
    drop = lambda s: {k: v for k, v in s.items() if not k.startswith(("tf_", "mamba_")) and k != "burn_in"}
    assert drop(tf.settings) == drop(mamba.settings)
    # burn_in only adds history before each training batch; docking raises it so the transformer sees a whole episode
    assert tf.settings["burn_in"] == (99 if tf.task.family == "docking" else mamba.settings["burn_in"])
    assert tf.settings["tf_layers"] * (tf.settings["tf_window"] - 1) <= tf.settings["burn_in"]
