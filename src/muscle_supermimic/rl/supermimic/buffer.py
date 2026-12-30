"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        body_dim: int,
        num_muscles: int,
        num_touch: int,
        device: str,
        *,
        contact_target_dim: int = 0,
        imp_state_dim: int = 0,
        validate_transitions: bool = False,
        store_power: bool = False,
        store_lm: bool = False,
    ):
        self.T, self.N, self.device = T, N, device
        f16 = torch.float16
        self.fields = {
            "s": ((body_dim,), torch.float32),
            "act": ((num_muscles,), f16),
            "touch": ((num_touch,), torch.float32),
            "a": ((num_muscles,), f16),
            "s1": ((body_dim,), torch.float32),
            "touch1": ((num_touch,), torch.float32),
            "r": ((), torch.float32),
            "f": ((), torch.long),
            "ep_step": ((), torch.int32),
            "done": ((), torch.bool),
        }
        if contact_target_dim:
            self.fields["contact"] = ((contact_target_dim,), torch.float32)
        if imp_state_dim:
            self.fields["imp_state"] = ((imp_state_dim,), torch.float32)
        if validate_transitions:
            self.fields["valid"] = ((), torch.bool)
        if store_power:
            self.fields["power"] = ((), torch.float32)
        if store_lm:
            self.fields["lm"] = ((num_muscles,), f16)
        self.data = {k: torch.zeros((T, N) + shape, dtype=dt, device=device) for k, (shape, dt) in self.fields.items()}
        self.ptr, self.size = 0, 0
        self.ptr_t = self.size_t = None
        self.sample_ptr_t = self.sample_size_t = None
        self.reserve = 0

    def use_device_ptr(self):
        self.ptr_t = torch.full((), self.ptr, dtype=torch.long, device=self.device)
        self.size_t = torch.full((), self.size, dtype=torch.long, device=self.device)

    def use_sample_snapshot(self, reserve: int):
        assert self.ptr_t is not None and 0 < reserve < self.T
        self.sample_ptr_t, self.sample_size_t = self.ptr_t.clone(), self.size_t.clone()
        self.reserve = reserve
        self.snapshot()

    def snapshot(self):
        self.sample_ptr_t.copy_(self.ptr_t)
        self.sample_size_t.copy_(torch.clamp(self.size_t, max=self.T - self.reserve))

    def add(self, tr: dict):
        for k in self.fields:
            self.data[k][self.ptr] = tr[k]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        if self.ptr_t is not None:
            self.ptr_t.fill_(self.ptr)
            self.size_t.fill_(self.size)

    def add_device(self, tr: dict):
        row = self.ptr_t.view(1)
        for k in self.fields:
            self.data[k].index_copy_(0, row, tr[k].unsqueeze(0).to(self.data[k].dtype))
        self.ptr_t.copy_((self.ptr_t + 1) % self.T)
        self.size_t.copy_(torch.clamp(self.size_t + 1, max=self.T))

    def advance_host(self):
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _size(self):
        if self.sample_size_t is not None:
            return self.sample_size_t
        return self.size_t if self.size_t is not None else self.size

    def _randint(self, lo: int, hi, B: int) -> torch.Tensor:
        if self.size_t is None:
            return torch.randint(lo, hi, (B,), device=self.device)
        n = hi - lo
        return lo + torch.minimum((torch.rand(B, device=self.device) * n).long(), n - 1)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        ptr = self.sample_ptr_t if self.sample_ptr_t is not None else self.ptr_t if self.ptr_t is not None else self.ptr
        return (ptr - self._size() + age) % self.T

    def _get(self, age: torch.Tensor, env: torch.Tensor, keys) -> dict:
        rows = self._row(age)
        out = {k: self.data[k][rows, env] for k in keys}
        for k in ("act", "a"):
            if k in out:
                out[k] = out[k].float()
        return out

    def _last_action(self, age: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        first = self.data["ep_step"][self._row(age), env] == 0
        prev = self.data["a"][self._row(age - 1), env].float()
        return torch.where(first.unsqueeze(-1), 0.0, prev)

    def sample_windows(self, B: int, k: int) -> dict:
        """Sample ``B`` contiguous ``k``-step windows and their validity mask."""
        t0 = self._randint(0, self._size() - k + 1, B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        keys = ("s", "act", "a", "s1", "touch1", "done")
        for opt in ("contact", "valid", "power"):
            if opt in self.fields:
                keys += (opt,)
        out = self._get(ages, env.unsqueeze(-1).expand_as(ages), keys)
        r0 = self._row(t0)
        if "contact" in self.fields:
            out["touch"] = self.data["touch"][r0, env]
        if "lm" in self.fields:
            out["lm0"] = self.data["lm"][r0, env].float()
        out["f0"] = self.data["f"][r0, env]
        d = out["done"].float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        if "valid" in out:
            out["mask"] = out["mask"] * out["valid"]
        return out

    def sample_starts(self, B: int, *, include_transition: bool = False) -> dict:
        """Sample ``B`` start states for imagination (age >= 1 so ``last_a`` exists)."""
        age = self._randint(1, self._size(), B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        keys = ("s", "act", "touch", "f", "ep_step") + (("a", "s1", "done") if include_transition else ())
        for opt in ("valid", "imp_state"):
            if opt in self.fields:
                keys += (opt,)
        start = self._get(age, env, keys)
        if "lm" in self.fields:
            start["lm"] = self.data["lm"][self._row(age), env].float()
        start["last_a"] = self._last_action(age, env)
        return start
