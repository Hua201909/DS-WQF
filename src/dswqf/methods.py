from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

try:
    from torch.func import functional_call
except ImportError:  # PyTorch < 2.0
    from torch.nn.utils.stateless import functional_call


BACKBONE_IDS = {"lstm", "bilstm", "cnn", "timemixer", "itransformer"}
OBJECTIVE_IDS = {
    "fgsm",
    "parameter_only",
    "fgsm_guided_parameter_only",
    "dual_space_clean_joint",
}
VALID_MODEL_IDS = BACKBONE_IDS | OBJECTIVE_IDS


def capture_rng_state(device: torch.device):
    cpu_state = torch.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None
    )
    return cpu_state, cuda_state


def restore_rng_state(state, device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if device.type == "cuda" and cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device=device)


def standard_fgsm(
    inputs: torch.Tensor,
    input_gradient: torch.Tensor,
    epsilon_f: float,
):
    """One-step L-infinity FGSM in standardized feature space."""
    with torch.no_grad():
        delta = float(epsilon_f) * torch.sign(input_gradient)
        x_adv = inputs + delta
    return x_adv.detach(), delta.detach()


def global_l2_parameter_perturbation(
    adversarial_gradients: tuple[torch.Tensor | None, ...],
    parameters: list[nn.Parameter],
    epsilon_s: float,
    tau: float = 1e-12,
):
    """Construct eta = epsilon_s * g / (||g||_2 + tau), globally normalized."""
    if len(adversarial_gradients) != len(parameters):
        raise ValueError("Gradient and parameter lists must have the same length.")
    grads = [
        torch.zeros_like(parameter) if gradient is None else gradient.detach()
        for parameter, gradient in zip(parameters, adversarial_gradients)
    ]
    if not grads:
        raise ValueError("No trainable parameter gradients are available.")

    norm_sq = torch.zeros((), device=grads[0].device, dtype=grads[0].dtype)
    for gradient in grads:
        norm_sq = norm_sq + torch.sum(gradient * gradient)
    global_norm = torch.sqrt(norm_sq)
    denominator = global_norm + float(tau)
    perturbations = [
        (float(epsilon_s) * gradient / denominator).detach()
        for gradient in grads
    ]
    return perturbations, float(global_norm.detach().item())


def _move_batch(inputs, targets, device):
    return (
        inputs.to(device, non_blocking=device.type == "cuda"),
        targets.to(device, non_blocking=device.type == "cuda"),
    )


def train_one_batch(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    model_id: str,
    method_cfg: dict[str, Any],
    device: torch.device,
    grad_clip_norm: float,
) -> dict[str, float]:
    """Train one mini-batch using a baseline, ablation, or DS-WQF objective.

    Objectives:
      backbone: L_clean
      fgsm: L_clean + lambda_f * L_adv
      parameter_only: L_clean + lambda_s * L(f_{theta+eta_clean}(x), y)
      fgsm_guided_parameter_only:
          L_clean + lambda_s * L(f_{theta+eta_adv}(x), y)
      dual_space_clean_joint:
          L_clean + lambda_s * L(f_{theta+eta_adv}(x_adv), y)

    The FGSM adversarial-loss gradient guides the global-L2 parameter
    perturbation in both guided objectives. The guided-parameter-only ablation
    evaluates the perturbed model on clean input, whereas full DS-WQF evaluates
    it on the jointly perturbed input and parameters.
    """
    if model_id not in VALID_MODEL_IDS:
        raise ValueError(
            f"Unsupported model ID: {model_id}. Available: {sorted(VALID_MODEL_IDS)}"
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    inputs, targets = _move_batch(inputs, targets, device)

    if model_id in BACKBONE_IDS:
        clean_prediction = model(inputs).squeeze(-1)
        clean_loss = criterion(clean_prediction, targets)
        total_loss = clean_loss
        stats = {
            "clean_loss": float(clean_loss.detach().item()),
            "guide_loss": 0.0,
            "adv_loss": 0.0,
            "guided_loss": 0.0,
            "weighted_adv_loss": 0.0,
            "weighted_guided_loss": 0.0,
            "input_delta_linf": 0.0,
            "parameter_delta_l2": 0.0,
            "guide_gradient_l2": 0.0,
        }
    else:
        x_for_grad = inputs.detach().requires_grad_(True)
        rng_before_clean = capture_rng_state(device)
        clean_prediction = model(x_for_grad).squeeze(-1)
        clean_loss = criterion(clean_prediction, targets)
        rng_after_clean = capture_rng_state(device)

        zero = torch.zeros((), device=device)
        guide_loss = zero
        guided_loss = zero
        weighted_adv_loss = zero
        weighted_guided_loss = zero
        parameter_delta_l2 = 0.0
        guide_gradient_l2 = 0.0
        delta_x = torch.zeros_like(inputs)
        parameters = [p for p in model.parameters() if p.requires_grad]
        parameter_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]

        parameter_gradients = None
        guided_inputs = None
        x_adv = None

        if model_id == "parameter_only":
            # Clean-gradient parameter perturbation for the parameter-only ablation.
            parameter_gradients = torch.autograd.grad(
                clean_loss,
                parameters,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            guided_inputs = inputs.detach()

        if model_id != "parameter_only":
            # Construct FGSM input using the clean-loss input gradient.
            input_gradient = torch.autograd.grad(
                clean_loss,
                x_for_grad,
                retain_graph=True,
                create_graph=False,
            )[0].detach()
            x_adv, delta_x = standard_fgsm(
                x_for_grad.detach(),
                input_gradient,
                epsilon_f=float(method_cfg.get("epsilon_f", 0.01)),
            )

            # Reuse the clean branch's dropout mask for the FGSM guide forward.
            restore_rng_state(rng_before_clean, device)
            guide_prediction = model(x_adv).squeeze(-1)
            guide_loss = criterion(guide_prediction, targets)
            restore_rng_state(rng_after_clean, device)

            if model_id == "fgsm":
                lambda_f = float(method_cfg.get("lambda_f_ablation", 0.01))
                weighted_adv_loss = lambda_f * guide_loss
                total_loss = clean_loss + weighted_adv_loss
            elif model_id in {"fgsm_guided_parameter_only", "dual_space_clean_joint"}:
                # DS-WQF variants use the FGSM-loss gradient to guide eta.
                parameter_gradients = torch.autograd.grad(
                    guide_loss,
                    parameters,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                guided_inputs = (
                    inputs.detach()
                    if model_id == "fgsm_guided_parameter_only"
                    else x_adv
                )
        if model_id != "fgsm":
            perturbations, guide_gradient_l2 = global_l2_parameter_perturbation(
                parameter_gradients,
                parameters,
                epsilon_s=float(method_cfg.get("epsilon_s", 0.01)),
                tau=float(method_cfg.get("tau", 1e-12)),
            )
            perturbation_by_name = dict(zip(parameter_names, perturbations))
            perturbed_parameters = {
                name: (
                    parameter + perturbation_by_name[name]
                    if parameter.requires_grad
                    else parameter
                )
                for name, parameter in model.named_parameters()
            }
            guided_prediction = functional_call(
                model, perturbed_parameters, (guided_inputs,)
            ).squeeze(-1)
            guided_loss = criterion(guided_prediction, targets)
            weighted_guided_loss = (
                float(method_cfg.get("lambda_s", 0.01)) * guided_loss
            )
            with torch.no_grad():
                parameter_delta_l2 = float(torch.sqrt(sum(
                    (perturbation.square().sum() for perturbation in perturbations),
                    torch.zeros((), device=device),
                )).item())

        if model_id == "fgsm":
            total_loss = clean_loss + weighted_adv_loss
        else:
            total_loss = clean_loss + weighted_guided_loss

        stats = {
            "clean_loss": float(clean_loss.detach().item()),
            "guide_loss": float(guide_loss.detach().item()),
            "adv_loss": float(guide_loss.detach().item()),
            "guided_loss": float(guided_loss.detach().item()),
            "weighted_adv_loss": float(weighted_adv_loss.detach().item()),
            "weighted_guided_loss": float(weighted_guided_loss.detach().item()),
            "input_delta_linf": float(delta_x.abs().max().item()),
            "parameter_delta_l2": parameter_delta_l2,
            "guide_gradient_l2": guide_gradient_l2,
        }

    if not torch.isfinite(total_loss):
        raise FloatingPointError(
            f"{model_id} training loss became NaN or Inf. Check data and hyperparameters."
        )

    total_loss.backward()
    clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
    optimizer.step()

    stats["total_loss"] = float(total_loss.detach().item())
    stats["batch_size"] = int(inputs.size(0))
    return stats
