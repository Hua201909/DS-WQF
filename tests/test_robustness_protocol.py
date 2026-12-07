import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from run_robustness import (
    _cpu_generator,
    _missing_perturb,
    _noise_perturb,
    _stable_seed,
)


class IdentityModel(torch.nn.Module):
    def forward(self, x):
        return x[..., :1].mean(dim=1)


def test_stable_seed_is_repeatable_and_keyed_by_scenario():
    a = _stable_seed(1234, "GuanYan", "gaussian_noise", 0.05)
    b = _stable_seed(1234, "GuanYan", "gaussian_noise", 0.05)
    c = _stable_seed(1234, "GuanYan", "gaussian_noise", 0.10)
    assert a == b
    assert a != c


def test_gaussian_noise_is_reproducible_for_matched_seed():
    x = torch.ones(4, 8, 5)
    y = torch.zeros(4)
    model = IdentityModel()
    first = _noise_perturb(0.05, _cpu_generator(101))(model, x, y)
    second = _noise_perturb(0.05, _cpu_generator(101))(model, x, y)
    assert torch.equal(first, second)


def test_missing_mask_is_reproducible_for_matched_seed():
    x = torch.ones(4, 8, 5)
    y = torch.zeros(4)
    model = IdentityModel()
    first = _missing_perturb(0.2, _cpu_generator(202))(model, x, y)
    second = _missing_perturb(0.2, _cpu_generator(202))(model, x, y)
    assert torch.equal(first, second)
    assert set(torch.unique(first).tolist()).issubset({0.0, 1.0})
