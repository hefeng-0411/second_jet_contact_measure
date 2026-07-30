"""Custom implicit autograd function that never differentiates solver traces."""

from __future__ import annotations

import torch

from ..energy.total import EnergyContext, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from ..tensor_ring.layout import TensorRingLayout
from .implicit_adjoint import implicit_adjoint
from .newton import NewtonOptions, implicit_newton_step
from .residual import evaluate_residual
from .structured_state import StructuredState, inner


class ImplicitStepFunction(torch.autograd.Function):
    """Root solve in forward; matrix-free implicit theorem in backward."""

    @staticmethod
    def forward(
        ctx,
        gx: torch.Tensor,
        gn: torch.Tensor,
        gb: torch.Tensor,
        ga: torch.Tensor,
        time_step: torch.Tensor,
        layout: TensorRingLayout,
        energy: TotalEnergy,
        operator: MetriplecticOperator,
        context: EnergyContext | None,
        options: NewtonOptions,
    ):
        state_minus = StructuredState(
            layout,
            gx.detach().contiguous(),
            gn.detach().contiguous(),
            gb.detach().contiguous(),
            ga.detach().contiguous(),
        ).masked()
        with torch.enable_grad():
            result = implicit_newton_step(
                state_minus,
                float(time_step.detach()),
                energy,
                operator,
                context,
                options,
            )
        if not result.converged:
            raise RuntimeError(
                f"implicit Protocol 3 forward did not converge: {result.residual_norm}"
            )
        ctx.layout = layout
        ctx.energy = energy
        ctx.operator = operator
        ctx.context = context
        ctx.options = options
        ctx.save_for_backward(
            *state_minus.cores,
            *result.state.detach().cores,
            time_step.detach(),
        )
        return tuple(core.detach() for core in result.state.cores)

    @staticmethod
    def backward(ctx, grad_gx, grad_gn, grad_gb, grad_ga):
        saved = ctx.saved_tensors
        state_minus = StructuredState(ctx.layout, *saved[:4])
        state_plus = StructuredState(ctx.layout, *saved[4:8])
        time_step = saved[8]
        incoming_values = []
        for gradient, reference in zip(
            (grad_gx, grad_gn, grad_gb, grad_ga), state_plus.cores
        ):
            incoming_values.append(
                torch.zeros_like(reference) if gradient is None else gradient
            )
        incoming = StructuredState(ctx.layout, *incoming_values).masked()
        with torch.enable_grad():
            adjoint = implicit_adjoint(
                state_plus,
                state_minus,
                incoming,
                float(time_step),
                ctx.energy,
                ctx.operator,
                ctx.context,
                ctx.options,
            )
            if not adjoint.converged:
                raise RuntimeError(
                    "implicit Protocol 3 adjoint linear solve did not converge"
                )
            evaluation = evaluate_residual(
                state_plus,
                state_minus,
                float(time_step),
                ctx.energy,
                ctx.operator,
                ctx.context,
                gonzalez_epsilon=ctx.options.gonzalez_epsilon,
            )
            time_step_gradient = inner(
                adjoint.linear_solution, evaluation.operator_gradient
            ).reshape_as(time_step)
        return (
            *adjoint.state_minus_adjoint.cores,
            time_step_gradient,
            None,
            None,
            None,
            None,
            None,
        )


def implicit_step_autograd(
    state_minus: StructuredState,
    time_step: torch.Tensor,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    options: NewtonOptions | None = None,
) -> StructuredState:
    if time_step.numel() != 1 or not time_step.dtype.is_floating_point:
        raise ValueError("time_step must be one floating tensor")
    options = options or NewtonOptions()
    outputs = ImplicitStepFunction.apply(
        *state_minus.cores,
        time_step,
        state_minus.layout,
        energy,
        operator,
        context,
        options,
    )
    return StructuredState(state_minus.layout, *outputs).masked()
