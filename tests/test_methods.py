import copy

import torch
from torch import nn

from dswqf.methods import (
    global_l2_parameter_perturbation,
    standard_fgsm,
    train_one_batch,
)


class TinyForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, x):
        return self.linear(x[:, -1, :])


def _run_batch(model_id, model, method_cfg):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = torch.tensor(
        [
            [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5]],
            [[0.4, 0.2, 0.1], [0.5, 0.3, 0.2], [0.6, 0.4, 0.3]],
            [[0.2, 0.5, 0.1], [0.3, 0.6, 0.2], [0.4, 0.7, 0.3]],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([0.4, 0.2, 0.5], dtype=torch.float32)
    return train_one_batch(
        model=model,
        inputs=inputs,
        targets=targets,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        model_id=model_id,
        method_cfg=method_cfg,
        device=torch.device("cpu"),
        grad_clip_norm=1.0,
    )


def test_standard_fgsm_linf_radius():
    x = torch.zeros(2, 3, 4)
    g = torch.tensor([[[1.0, -1.0, 0.0, 2.0]] * 3] * 2)
    x_adv, delta = standard_fgsm(x, g, epsilon_f=0.01)
    assert torch.allclose(delta.abs().max(), torch.tensor(0.01))
    assert torch.allclose(x_adv, x + delta)


def test_global_l2_parameter_radius():
    parameters = [
        nn.Parameter(torch.zeros(2)),
        nn.Parameter(torch.zeros(3)),
    ]
    grads = (torch.tensor([3.0, 4.0]), torch.tensor([0.0, 0.0, 0.0]))
    perturbations, norm = global_l2_parameter_perturbation(
        grads, parameters, epsilon_s=0.2
    )
    global_norm = torch.sqrt(sum(d.square().sum() for d in perturbations))
    assert abs(norm - 5.0) < 1e-6
    assert abs(global_norm.item() - 0.2) < 1e-5


def test_full_ds_wqf_is_clean_plus_guided_loss_only():
    torch.manual_seed(13)
    model = TinyForecaster()
    stats = _run_batch(
        "dual_space_clean_joint",
        model,
        {
            "epsilon_f": 0.01,
            "epsilon_s": 0.01,
            "lambda_s": 0.2,
            "lambda_f_ablation": 999.0,  # Must not enter the DS-WQF objective.
            "tau": 1e-12,
        },
    )
    assert stats["weighted_adv_loss"] == 0.0
    assert stats["parameter_delta_l2"] > 0.0
    assert abs(
        stats["total_loss"]
        - (stats["clean_loss"] + stats["weighted_guided_loss"])
    ) < 1e-6


def test_lambda_f_ablation_does_not_change_full_ds_wqf():
    torch.manual_seed(17)
    model_a = TinyForecaster()
    model_b = copy.deepcopy(model_a)

    stats_a = _run_batch(
        "dual_space_clean_joint",
        model_a,
        {"epsilon_f": 0.02, "epsilon_s": 0.01, "lambda_s": 0.1,
         "lambda_f_ablation": 0.0, "tau": 1e-12},
    )
    stats_b = _run_batch(
        "dual_space_clean_joint",
        model_b,
        {"epsilon_f": 0.02, "epsilon_s": 0.01, "lambda_s": 0.1,
         "lambda_f_ablation": 100.0, "tau": 1e-12},
    )
    assert abs(stats_a["total_loss"] - stats_b["total_loss"]) < 1e-7
    for parameter_a, parameter_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.allclose(parameter_a, parameter_b, atol=1e-7)



def test_clean_gradient_parameter_only_ablation_runs():
    torch.manual_seed(18)
    model = TinyForecaster()
    stats = _run_batch(
        "parameter_only",
        model,
        {"epsilon_s": 0.02, "lambda_s": 0.1, "tau": 1e-12},
    )
    assert stats["parameter_delta_l2"] > 0.0
    assert stats["weighted_adv_loss"] == 0.0
    assert abs(
        stats["total_loss"]
        - (stats["clean_loss"] + stats["weighted_guided_loss"])
    ) < 1e-6


def test_fgsm_guided_parameter_only_ablation_runs_and_uses_guided_loss():
    torch.manual_seed(19)
    model = TinyForecaster()
    stats = _run_batch(
        "fgsm_guided_parameter_only",
        model,
        {"epsilon_f": 0.01, "epsilon_s": 0.02, "lambda_s": 0.1, "tau": 1e-12},
    )
    assert stats["parameter_delta_l2"] > 0.0
    assert stats["guided_loss"] > 0.0
    assert stats["weighted_adv_loss"] == 0.0
    assert abs(
        stats["total_loss"]
        - (stats["clean_loss"] + stats["weighted_guided_loss"])
    ) < 1e-6


def test_fgsm_ablation_uses_direct_adversarial_term():
    torch.manual_seed(23)
    model = TinyForecaster()
    stats = _run_batch(
        "fgsm",
        model,
        {"epsilon_f": 0.01, "lambda_f_ablation": 0.25},
    )
    assert stats["weighted_adv_loss"] > 0.0
    assert abs(
        stats["total_loss"]
        - (stats["clean_loss"] + stats["weighted_adv_loss"])
    ) < 1e-6
