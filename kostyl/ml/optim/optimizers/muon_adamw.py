from collections.abc import Callable
from collections.abc import Iterable
from typing import Any
from typing import Literal
from typing import NotRequired
from typing import TypedDict
from typing import TypeVar
from typing import overload
from typing import override

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim import Muon
from torch.optim import Optimizer


AdjustLR = Literal["original", "match_rms_adamw"]
LossT = TypeVar("LossT", bound=Tensor | float)


class BaseParams(TypedDict):
    """Parameters and optional per-group overrides shared by Muon and AdamW."""

    params: Iterable[Tensor]
    lr: NotRequired[float]
    weight_decay: NotRequired[float]
    eps: NotRequired[float]


class AdamWParams(BaseParams):
    """A group updated by AdamW with optional AdamW-specific settings."""

    algorithm: Literal["adamw"]
    betas: NotRequired[tuple[float, float]]
    amsgrad: NotRequired[bool]
    maximize: NotRequired[bool]
    foreach: NotRequired[bool | None]
    fused: NotRequired[bool | None]


class MuonParams(BaseParams):
    """A group of real 2D tensors updated by Muon."""

    algorithm: Literal["muon"]
    momentum: NotRequired[float]
    nesterov: NotRequired[bool]
    ns_coefficients: NotRequired[tuple[float, float, float]]
    ns_steps: NotRequired[int]
    adjust_lr_fn: NotRequired[AdjustLR | None]


ParamGroup = AdamWParams | MuonParams


class MuonAdamW(Optimizer):
    """
    Apply Muon or AdamW to each parameter group according to its ``algorithm`` key.

    Both optimizers share a single state dictionary and expose their groups through
    ``param_groups``, so schedulers and checkpoints can use the usual optimizer API.
    When loading a checkpoint, each group's ``algorithm`` must match the group at
    the same position in the current optimizer.

    Example:
        >>> layer = torch.nn.Linear(8, 4)
        >>> optimizer = MuonAdamW([
        ...     {"params": [layer.weight], "algorithm": "muon"},
        ...     {"params": [layer.bias], "algorithm": "adamw", "weight_decay": 0.0},
        ... ])
    """

    def __init__(
        self,
        params: list[ParamGroup],
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        muon_eps: float = 1e-7,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
        ns_steps: int = 5,
        adjust_lr_fn: AdjustLR | None = None,
    ) -> None:
        """
        Set the defaults used by each algorithm. Group settings override these values.

        Args:
            params: List of groups, each with an ordered iterable of tensors in
                ``params`` and an ``algorithm`` of ``"muon"`` or ``"adamw"``.
                Muon requires real 2D tensors.
            lr: Base learning rate for both algorithms.
            weight_decay: Decoupled weight decay coefficient for both algorithms.
            betas: Decay rates for AdamW's first and second moment estimates.
            eps: Stability term added to the AdamW denominator.
            muon_eps: Lower bound on the normalization denominator in Muon's
                Newton-Schulz iteration. Override it in a Muon group with ``eps``.
            momentum: Momentum coefficient for Muon.
            nesterov: Whether Muon uses Nesterov momentum.
            ns_coefficients: Coefficients of Muon's Newton-Schulz polynomial.
            ns_steps: Number of Newton-Schulz iterations per Muon update.
            adjust_lr_fn: Muon learning rate scaling rule. ``None`` selects
                ``"original"``. Use ``"match_rms_adamw"`` to target the RMS
                update magnitude of AdamW.
        """
        if not isinstance(params, list):
            raise TypeError("params must be a list of parameter groups")
        if not all(isinstance(group, dict) for group in params):
            raise TypeError("Each parameter group must be a dict")

        self.adamw_optimizer = AdamW(
            [{"params": []}],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        self.muon_optimizer = Muon(
            [{"params": []}],
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            ns_steps=ns_steps,
            eps=muon_eps,
            adjust_lr_fn=adjust_lr_fn,
        )

        # Optimizer.__init__ calls our add_param_group.
        super().__init__(
            [dict(group) for group in params],
            defaults={"lr": lr, "weight_decay": weight_decay},
        )
        self._sync_children()

    def _sync_children(self) -> None:
        """Give each child references to its own groups and the shared optimizer state."""
        for algorithm, optimizer in (
            ("adamw", self.adamw_optimizer),
            ("muon", self.muon_optimizer),
        ):
            optimizer.param_groups = [
                group for group in self.param_groups if group["algorithm"] == algorithm
            ]
            optimizer.state = self.state

    @override
    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """
        Register a group and fill in missing options from its algorithm's defaults.

        Args:
            param_group: Group with an ``algorithm`` key and an ordered iterable of
                tensors in ``params``. Each tensor may appear only once in the optimizer.

        Raises:
            ValueError: If the algorithm is unknown, parameters overlap, a Muon
                tensor is complex or has rank other than two, or the group requests
                differentiable steps.
            TypeError: If ``params`` is a single tensor, a set, or contains non-tensors.
        """
        group = dict(param_group)

        match group.get("algorithm"):
            case "adamw":
                child = self.adamw_optimizer
            case "muon":
                child = self.muon_optimizer
            case algorithm:
                raise ValueError(f"Unsupported algorithm: {algorithm}")

        raw_params = group["params"]
        if isinstance(raw_params, (Tensor, set, frozenset)):
            raise TypeError("params must be an ordered iterable of tensors")

        tensors = list(raw_params)
        if not all(isinstance(p, Tensor) for p in tensors):
            raise TypeError("Only tensors are supported in params")
        if len(set(map(id, tensors))) != len(tensors):
            raise ValueError("Duplicate parameters in group")
        if group["algorithm"] == "muon" and any(
            p.ndim != 2 or p.is_complex() for p in tensors
        ):
            raise ValueError("Muon requires real 2D parameters")
        if group.get("differentiable", False):
            raise ValueError("Differentiable optimizer steps are not supported")

        group["params"] = tensors
        for key, value in child.defaults.items():
            group.setdefault(key, value)

        super().add_param_group(group)
        self._sync_children()

    @override
    def __getstate__(self) -> dict[str, Any]:
        """Include both child optimizers when pickling the wrapper."""
        return {
            **super().__getstate__(),
            "adamw_optimizer": self.adamw_optimizer,
            "muon_optimizer": self.muon_optimizer,
        }

    @override
    def __setstate__(self, state: dict[str, Any]) -> None:
        """Validate group algorithms before replacing the shared optimizer state."""
        saved_groups = state["param_groups"]
        # Unpickling starts with an empty instance. load_state_dict has existing groups.
        current_groups = getattr(self, "param_groups", saved_groups)
        for index, (saved, current) in enumerate(
            zip(saved_groups, current_groups, strict=True)
        ):
            algorithm = saved.get("algorithm")
            if algorithm not in ("muon", "adamw"):
                raise ValueError(
                    f"Invalid algorithm {algorithm!r} in checkpoint parameter group {index}. "
                    "Expected 'muon' or 'adamw'."
                )
            expected = current["algorithm"]
            if algorithm != expected:
                raise ValueError(
                    f"Checkpoint parameter group {index} uses algorithm {algorithm!r}, "
                    f"but the current group uses {expected!r}."
                )

        super().__setstate__(state)
        self._sync_children()
        return

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], LossT]) -> LossT: ...

    @overload
    def step(self, closure: Callable[[], LossT] | None) -> LossT | None: ...

    @override
    @torch.no_grad()
    def step(self, closure: Callable[[], LossT] | None = None) -> LossT | None:
        """
        Update the AdamW groups first, then the Muon groups.

        Args:
            closure: Optional callable run once with gradients enabled before
                either optimizer updates its parameters.

        Returns:
            The loss returned by the closure, or ``None`` if no closure was supplied.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.adamw_optimizer.step()
        self.muon_optimizer.step()
        return loss
