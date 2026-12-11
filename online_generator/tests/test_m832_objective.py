import torch

from roban_motion.m832_objective import event_return, gaussian_action, score_loss


def test_event_reward_and_bootstrap_gradient():
    r = torch.tensor([[3.], [4.], [5.]], requires_grad=True)
    v = torch.tensor([[0.], [2.], [4.], [8.]], requires_grad=True)
    d = torch.zeros_like(r)
    events = torch.tensor([[True], [False], [False]])
    reward, bootstrap, _ = event_return(r, d, v, events, .9)
    torch.testing.assert_close(reward, torch.tensor([3.]))
    torch.testing.assert_close(bootstrap, torch.tensor([1.8]))
    g_r, g_v = torch.autograd.grad((reward + bootstrap).sum(), (r, v))
    torch.testing.assert_close(g_r[:, 0], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(g_v[:, 0], torch.tensor([0., .9, 0., 0.]))


def test_terminal_precedes_event_and_bootstrap():
    r = torch.tensor([[3.], [4.], [5.]])
    v = torch.tensor([[0.], [2.], [4.], [8.]])
    d = torch.tensor([[1.], [0.], [0.]])
    a, b, diag = event_return(r, d, v, torch.ones_like(r, dtype=torch.bool), .9)
    torch.testing.assert_close(a + b, torch.tensor([3.]))
    assert float(diag["cut_trigger_rate"]) == 0


def test_no_event_matches_full_loss_and_gradient():
    x = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    d = x.sigmoid() * .2
    values = torch.cat((x[:1], x.square()))
    a, b, _ = event_return(x, d, values, None, .99)
    expected = x[-1] + .99 * (1 - d[-1]) * values[-1]
    for k in (1, 0):
        expected = x[k] + .99 * (1 - d[k]) * expected
    c, e, _ = event_return(x, d, values, torch.zeros_like(d, dtype=torch.bool), .99)
    torch.testing.assert_close(a + b, expected)
    torch.testing.assert_close(a + b, c + e, atol=0, rtol=0)
    g1 = torch.autograd.grad((a + b).sum(), x, retain_graph=True)[0]
    g2 = torch.autograd.grad((c + e).sum(), x)[0]
    torch.testing.assert_close(g1, g2, atol=0, rtol=0)


def test_score_gradient_reaches_actions_after_cut_without_advantage_gradient():
    mean = torch.tensor([[[.5]], [[-.5]]], requires_grad=True)
    action, log_prob = gaussian_action(mean, torch.tensor([[[1.]], [[-2.]]]), .2)
    reward = action[..., 0]
    v = torch.zeros(3, 1, requires_grad=True)
    d = torch.zeros_like(reward)
    events = torch.tensor([[True], [False]])
    a, b, _ = event_return(reward, d, v, events, .9)
    loss = score_loss(reward, d, v, log_prob, .9, .95)
    pw = torch.autograd.grad((a + b).sum(), mean, retain_graph=True)[0]
    lr, v_grad = torch.autograd.grad(loss, (mean, v), allow_unused=True)
    assert pw[1].item() == 0
    assert lr[1].item() != 0 and lr.isfinite().all()
    assert v_grad is None


def test_frozen_critic_preserves_value_state_gradient_and_finite_difference():
    x = torch.tensor([[.7], [.3]], dtype=torch.float64, requires_grad=True)
    model = torch.nn.Linear(1, 1, dtype=x.dtype).requires_grad_(False)
    critic = torch.nn.Linear(1, 1, dtype=x.dtype).requires_grad_(False)

    def objective(z, event):
        state = model(z).squeeze(-1)
        v = torch.cat((torch.zeros_like(state[:1]), critic(state[:, None]).squeeze(-1)))[:, None]
        return sum(event_return((state ** 2)[:, None], torch.zeros(2, 1), v, event, .9)[:2]).sum()

    for event in (None, torch.tensor([[True], [False]])):
        gradient = torch.autograd.grad(objective(x, event), x)[0]
        e = torch.tensor([[1e-5], [0.]], dtype=x.dtype)
        numeric = (objective(x + e, event) - objective(x - e, event)) / (2e-5)
        torch.testing.assert_close(gradient[0, 0], numeric, atol=1e-8, rtol=1e-8)
        assert gradient.isfinite().all()
    assert all(p.grad is None for p in (*model.parameters(), *critic.parameters()))


def test_critic_migration_and_paired_configs():
    import pytest

    pytest.importorskip("isaaclab_newton")
    from roban_motion.m832_learner import GROUPS, config, expand_critic
    from supermimic.networks import Critic
    original = Critic(970)
    original.norm.update(torch.randn(8, 970))
    critic = expand_critic(original)
    x = torch.randn(4, 1038)
    torch.testing.assert_close(original(x[:, :970]), critic(x), atol=2e-6, rtol=2e-6)
    a, b, c = [config(group)[0] for group in GROUPS]
    assert a["training"] == b["training"] == c["training"]
    assert a["training"]["wm_window"] == 8
    assert {k for k in a if a[k] != b[k]} <= {"group", "description", "wm_type"}
    assert {k for k in b if b[k] != c[k]} <= {"group", "description", "gradient_cut", "gradient_cut_cfg"}
