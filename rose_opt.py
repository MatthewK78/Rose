from __future__ import annotations
import torch

# Copyright 2026 Matthew Everet Kieren. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

class Rose(torch.optim.Optimizer):
    """Range-Of-Slice Equilibration optimizer, v2.0.1

    In loving memory of my mother, Rose Kieren.

    Rose scales the current gradient without storing per-parameter gradient
    history. For normalization, a vector is one slice; for rank two or higher,
    each grad[i, ...] is one slice. A multi-element slice uses the range of its
    working gradient together with zero: max(0, slice_max) - min(0, slice_min).
    Stabilization may increase this divisor. A scalar or single-element slice
    uses sign(g) instead, at the same effective step size.

    Args:
        params: Iterable of parameters or optimizer parameter-group dicts.
            Parameters must be dense, strided, real floating-point tensors.
        lr: Base learning rate. For step-size scaling only, treat (N,) as
            (N, 1). If the leading size m exceeds the last-axis width w,
            the gradient step uses lr * sqrt(m / w); otherwise it uses lr.
            A vector of length N > 1 thus uses lr * sqrt(N) with one shared
            divisor. Scalars and weight decay always use the base learning rate.
        weight_decay: Decoupled decay strength, applied before the gradient
            update. Set to zero, False, or None to skip decay.
        wd_schedule: None (default), False, 0.0, and -0.0 leave decay
            uncoupled. The integer 0 is not accepted. True and nonzero floats
            require positive weight_decay. If True, use the group's max_lr if
            present, otherwise initial_lr. A nonzero float supplies the
            reference directly. For a positive reference, multiply the decay
            coefficient by lr / ref; the exponent is then
            -weight_decay * lr**2 / ref. A nonpositive reference leaves
            ordinary decay in effect.
        centralize: For rank >= 2 with multi-element slices, True (default)
            subtracts each slice's mean from its working gradient. The
            centered values are used for both the range and the gradient
            step. False or None disables centering.
        stabilize: For rank >= 2 with multi-element slices, True (default)
            lifts below-mean divisors toward the mean divisor across this
            tensor's slices. No divisor is lowered. False or None disables
            stabilization.
        bf16_sr: Use stochastic rounding only when writing back BF16
            parameters. True (default) uses the default RNG; a torch.Generator
            must be on the same device as each BF16 parameter in the group.
            False or None disables stochastic rounding.
        compute_dtype: Working dtype for the gradient and parameter update.
            None uses the parameter dtype, except that BF16 parameters with
            stochastic rounding use FP32. Native FP16 updates stay in FP16
            without stochastic rounding, even when bf16_sr=True. With FP64
            compute, BF16 stochastic write-back converts the result to FP32
            before rounding. Explicit FP16 or BF16 compute requires
            bf16_sr=False or None, regardless of the parameter dtype.

    Note: It is recommended that you disable gradient clipping. Rose bounds
    the gradient contribution to each element by the effective step size.

    Copyright 2026 Matthew Everet Kieren. All Rights Reserved.
    Licensed under the Apache License, Version 2.0.
    """

    _DTYPES = {
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float16": torch.float16, "fp16": torch.float16,
        "float32": torch.float32, "fp32": torch.float32,
        "float64": torch.float64, "fp64": torch.float64,
        "none": None, "null": None, "false": None
    }

    def __init__(
        self,
        params,
        lr: float,
        *,
        weight_decay: float | None = 1e-3,
        wd_schedule: bool | float | None = None,
        centralize: bool | None = True,
        stabilize: bool | None = True,
        bf16_sr: bool | torch.Generator | None = True,
        compute_dtype: torch.dtype | str | None = "fp32"
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            wd_schedule=wd_schedule,
            centralize=centralize,
            stabilize=stabilize,
            bf16_sr=bf16_sr,
            compute_dtype=self._parse_dtype(compute_dtype)
        )

        super().__init__(params, defaults)
        self._bf16_sr_work = {}  # cache


    def add_param_group(self, param_group: dict) -> None:
        """Add a parameter group and remove it if validation fails."""

        super().add_param_group(param_group)
        try:
            self._validate_group(self.param_groups[-1])
        except Exception:
            # The base class already appended the group; roll back failed validation.
            self.param_groups.pop()
            raise


    def __setstate__(self, state: dict) -> None:
        """Validate saved groups, restore state, and reset the bf16_sr cache."""

        for group in state["param_groups"]:
            self._validate_group(group)
        super().__setstate__(state)
        self._bf16_sr_work = {}


    @torch.no_grad()
    def step(self, closure: object | None = None) -> torch.Tensor | None:
        """Update parameters and return the closure's result, or None.

        If supplied, the closure runs once with gradients enabled. A parameter
        with no gradient or no elements is skipped, including weight decay.
        A present but all-zero gradient does not skip decay and may still
        trigger dtype conversion or BF16 stochastic rounding.
        """

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            bf16_sr = group["bf16_sr"]
            generator = bf16_sr if isinstance(bf16_sr, torch.Generator) else None
            decay = self._decay_multiplier(group)

            for p in group["params"]:
                if (g := p.grad) is None or p.numel() == 0:
                    continue
                if g.layout != torch.strided or g.is_nested:
                    raise RuntimeError("Rose requires dense, strided gradients")
                self._update_(p, g, group, decay, generator)

        return loss


    def _parse_dtype(
        self, dtype: torch.dtype | str | None, name: str = "compute_dtype"
    ) -> torch.dtype | None:
        """Return a supported compute dtype or None, resolving string aliases."""

        if isinstance(dtype, str):
            try:
                dtype = self._DTYPES[dtype.strip().lower()]
            except KeyError:
                raise ValueError(f"Invalid {name}: {dtype!r}") from None

        if dtype is None:
            return None
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f"`{name}` must be a torch.dtype, str, or None")
        if dtype not in self._DTYPES.values():
            raise ValueError(f"{name} must be fp16, bf16, fp32, fp64, or None")

        return dtype


    def _validate_group(self, group: dict) -> None:
        """Validate group settings and normalize the compute dtype."""

        lr = group["lr"]
        weight_decay = group["weight_decay"]
        wd_schedule = group["wd_schedule"]

        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay is not None and weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if wd_schedule not in (False, None) and (weight_decay is None or weight_decay <= 0):
            raise ValueError("`wd_schedule` requires a positive `weight_decay`")
        if not isinstance(wd_schedule, bool | None | float):
            raise TypeError("wd_schedule must be a bool, None, or float")

        for key in ("centralize", "stabilize"):
            if not isinstance(group[key], bool | None):
                raise TypeError(f"{key} must be a bool or None")

        bf16_sr = group["bf16_sr"]
        if not isinstance(bf16_sr, bool | None | torch.Generator):
            raise TypeError("bf16_sr must be a bool, None, or torch.Generator")
        rng_device = bf16_sr.device if isinstance(bf16_sr, torch.Generator) else None

        dtype = group["compute_dtype"] = self._parse_dtype(group["compute_dtype"])
        if bf16_sr not in (False, None) and dtype in (torch.bfloat16, torch.float16):
            raise ValueError("bf16_sr is incompatible with compute_dtype='bf16' or 'fp16'")

        for p in group["params"]:
            if p.is_meta or p.layout != torch.strided or p.is_nested:
                raise RuntimeError("Rose requires non-meta, dense, strided parameters")
            if not p.is_floating_point():
                raise ValueError("Rose requires real floating-point parameters")
            if not dtype and p.dtype not in self._DTYPES.values():
                raise ValueError(f"Rose requires an explicit compute_dtype for {p.dtype}")
            if rng_device and p.dtype == torch.bfloat16 and p.device != rng_device:
                raise ValueError(f"bf16_sr generator is on {rng_device}, expected {p.device}")


    def _update_(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        group: dict,
        decay: float | None,
        generator: torch.Generator | None
    ) -> None:
        """Update one nonempty parameter without modifying its gradient.

        Apply decay first, using the multiplier computed from the group's base
        learning rate. Only the gradient contribution uses the slice-compensated
        step size. Multi-element slices use range division, singleton slices
        use the gradient sign.
        """

        bf16_sr = p.dtype == torch.bfloat16 and group["bf16_sr"] not in (False, None)
        dtype = group["compute_dtype"]
        if dtype is None and bf16_sr:
            dtype = torch.float32  # In native mode, promote only BF16 with SR.

        # Centering and sign extraction can overwrite grad, so copy even when
        # no cast is needed. The working parameter, in contrast, can be p itself.
        grad = g.to(dtype, memory_format=torch.contiguous_format, copy=True)
        param = p.to(dtype)

        slice_dims = tuple(range(1, grad.ndim))
        n_slices = grad.shape[0] if slice_dims else 1
        step_lr = float(group["lr"])

        # Width is last-axis size, not slice's element count. Treat (N,) as (N, 1).
        if slice_dims and n_slices > (width := grad.shape[-1]):
            step_lr *= (n_slices / width) ** 0.5
        elif grad.ndim == 1 and grad.numel() > 1:
            step_lr *= grad.numel() ** 0.5

        if decay is not None:
            param.mul_(decay)

        if grad.numel() > n_slices:
            # _denom_ may center grad in place. Use that same grad as the numerator.
            denom = self._denom_(grad, slice_dims, group)
            param.addcdiv_(grad, denom, value=-step_lr)
        else:
            # One value per slice: skip centering and division, but keep step_lr.
            param.sub_(grad.sign_(), alpha=step_lr)  # signSGD

        if bf16_sr:
            self._bf16_sr_(param, p, generator)
        elif param is not p:
            p.copy_(param)  # only if param is not an alias of p


    def _denom_(
        self,
        grad: torch.Tensor,
        slice_dims: tuple[int, ...],
        group: dict
    ) -> torch.Tensor:
        """Return broadcastable divisors, optionally centering grad in place.

        grad is the private working copy and remains the numerator used by the
        caller. A vector gets one scalar divisor. For rank two or higher, the
        result has shape (grad.shape[0], 1, ..., 1), one divisor per slice.

        The caller handles singleton slices separately; every slice reaching
        this method has more than one element.
        """

        if slice_dims:
            shape = (grad.shape[0],) + (1,) * len(slice_dims)
            buff = grad.new_empty(shape)

            if group["centralize"]:
                torch.mean(grad, dim=slice_dims, keepdim=True, out=buff)
                grad.sub_(buff)

            # Flatten only the non-leading axes. aminmax writes the slice minima
            # into the reusable buffer and the maxima into the future divisors.
            denom = torch.empty_like(buff)
            torch.aminmax(grad.flatten(1), dim=1, out=(buff.view(-1), denom.view(-1)))
        else:
            # A vector is one whole slice and is neither centered nor stabilized.
            buff, denom = torch.aminmax(grad)

        # Include zero in the interval: D = max(0, slice_max) - min(0, slice_min).
        denom.clamp_min_(0.0).sub_(buff.clamp_max_(0.0))

        if slice_dims and group["stabilize"]:
            self._stabilize_(denom, buff)

        # Stabilization must see the actual ranges, including zeros. Only now
        # replace remaining zeros with one, leave small nonzero divisors alone.
        denom.add_(torch.logical_not(denom, out=buff))
        return denom


    def _stabilize_(self, denom: torch.Tensor, buff: torch.Tensor) -> None:
        """Lift below-mean slice divisors in place; leave larger ones unchanged.

        Let mu and sigma be the mean and population standard deviation of this
        tensor's slice divisors. In exact arithmetic, each divisor D becomes

            D + tau * max(mu - D, 0)

        where tau = mu / (mu + sigma), or zero when mu is zero. Greater
        relative spread gives the cross-slice mean less influence.
        """

        std, mean = torch.std_mean(denom, correction=0)  # population statistics

        # If all divisors are zero, avoid 0/0 without changing the numerator:
        # tau should be zero. Reuse the std scalar once sigma is no longer needed.
        std.add_(mean.add(mean.logical_not()))
        tau = torch.div(mean, std, out=std)

        # A plain blend would also pull above-mean divisors down, amplifying
        # those slices' updates. Keep the original wherever the blend is smaller.
        torch.lerp(denom, mean, tau, out=buff)
        torch.maximum(denom, buff, out=denom)


    def _decay_multiplier(self, group: dict) -> float | None:
        """Return the pre-update decay multiplier, or None if decay is disabled.

        With base learning rate eta and decay strength wd, the multiplier is
        exp(-eta * wd). A positive schedule reference r scales wd by eta / r,
        giving exp(-wd * eta**2 / r). Neither case uses the slice-compensated
        learning rate.

        With decay enabled and wd_schedule=True, the first call records a
        missing initial_lr, even if max_lr exists or no parameter has a gradient.
        """

        if not (wd := group["weight_decay"]):
            return None
        wd = float(wd)
        lr = float(group["lr"])

        if schedule := group["wd_schedule"]:
            if schedule is True:
                # Record initial_lr independently of which reference we use.
                initial_lr = float(group.setdefault("initial_lr", lr))
                ref_lr = float(group.get("max_lr", initial_lr))
            else:
                ref_lr = float(schedule)  # Explicit float reference.

            # A nonpositive reference leaves ordinary exponential decay in effect.
            if ref_lr > 0:
                wd *= lr / ref_lr

        # Only None disables decay.
        return torch.e ** (-(lr * wd))  # exponential weight decay


    def _bf16_sr_(self, param, p, generator):
        """Stochastically round a working tensor to BF16 and write it into p.

        Treat param as disposable: if it is already contiguous FP32, the
        integer additions below can overwrite its storage.

        One random phase is shared by all elements of this tensor. For an
        FP32 value between finite BF16 neighbors, each element has the correct
        rounding probability, but decisions across elements are not independent.
        """

        param = param.to(torch.float32).resolve_neg().contiguous()
        bits = param.view(-1).view(torch.int32)
        n, m = bits.numel(), 1 << 16
        rows, tail = divmod(n, m)

        # Full block j reads table[j : j + m], so the last full block needs
        # m + rows - 1 entries. The shorter tail fits in that same table.
        # With no full blocks, only the tail entries are needed.
        length = m + rows - 1 if rows else tail

        # Cache the deterministic offsets and scratch space, not the random phase
        # value. Scratch reuse assumes updates on this device are stream-ordered.
        work = self._bf16_sr_work.get(param.device)
        if work is None or work[0].numel() < length:
            # 25033 = (~2**16 / phi**2): golden-ratio stride to spread short runs.
            # It's odd, so it visits all 2**16 offsets exactly once per period.
            base = torch.arange(length, device=param.device, dtype=torch.int32)
            base.mul_(25033).bitwise_and_(m - 1)
            work = base, torch.empty_like(base), bits.new_empty(())
            self._bf16_sr_work[param.device] = work

        # One fresh phase per tensor makes each element's offset uniform, but
        # not independent of the offsets used elsewhere in the tensor.
        base, buff, phase = work
        phase.random_(m, generator=generator)
        table = buff[:length]
        torch.add(base[:length], phase, out=table)
        table.bitwise_and_(m - 1)

        # Successive full blocks read windows starting one entry apart. The
        # windows overlap but are never written to; only bits is modified.
        # The tail reads the prefix of the next window.
        head = rows * m
        if rows:
            bits[:head].view(rows, m).add_(table.as_strided((rows, m), (1, 1)))
        if tail:
            bits[head:].add_(table[rows:rows + tail])

        # Adding the offset carries into the retained high word with probability
        # low_word / 2**16. On little-endian systems, [1::2] selects those high
        # words directly as BF16 values, with no further numerical rounding.
        p.copy_(bits.view(torch.bfloat16)[1::2].view_as(p))
