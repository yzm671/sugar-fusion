import copy
import torch
from torch.nn.modules.batchnorm import _BatchNorm

class EMAModel:
    """
    Exponential Moving Average of models weights
    """

    def __init__(
        self,
        model,
        update_after_step=0,
        inv_gamma=1.0,
        power=2 / 3,
        min_value=0.0,
        max_value=0.9999
    ):
        """
        @crowsonkb's notes on EMA Warmup:
            If gamma=1 and power=1, implements a simple average. gamma=1, power=2/3 are good values for models you plan
            to train for a million or more steps (reaches decay factor 0.999 at 31.6K steps, 0.9999 at 1M steps),
            gamma=1, power=3/4 for models you plan to train for less (reaches decay factor 0.999 at 10K steps, 0.9999
            at 215.4k steps).
        Args:
            inv_gamma (float): Inverse multiplicative factor of EMA warmup. Default: 1.
            power (float): Exponential factor of EMA warmup. Default: 2/3.
            min_value (float): The minimum EMA decay rate. Default: 0.
        """

        self.averaged_model = model
        self.averaged_model.eval()
        self.averaged_model.requires_grad_(False)

        self.update_after_step = update_after_step
        self.inv_gamma = inv_gamma
        self.power = power
        self.min_value = min_value
        self.max_value = max_value

        self.decay = 0.0
        self.optimization_step = 0
        self._cache_key: tuple | None = None
        self._bn_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._same_dtype_src: list[torch.Tensor] = []
        self._same_dtype_ema: list[torch.Tensor] = []
        self._diff_dtype_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _compute_cache_key(self, new_model) -> tuple:
        p_src = next(new_model.parameters(), None)
        p_ema = next(self.averaged_model.parameters(), None)
        return (
            id(new_model),
            (p_src.data_ptr(), p_src.device, p_src.dtype) if p_src is not None else None,
            (p_ema.data_ptr(), p_ema.device, p_ema.dtype) if p_ema is not None else None,
        )

    def _rebuild_param_cache(self, new_model) -> None:
        self._bn_pairs = []
        self._same_dtype_src = []
        self._same_dtype_ema = []
        self._diff_dtype_pairs = []
        for module, ema_module in zip(new_model.modules(), self.averaged_model.modules()):
            is_bn = isinstance(module, _BatchNorm)
            for param, ema_param in zip(module.parameters(recurse=False), ema_module.parameters(recurse=False)):
                if isinstance(param, dict):
                    raise RuntimeError('Dict parameter not supported')
                if is_bn:
                    self._bn_pairs.append((param, ema_param))
                elif not param.requires_grad:
                    continue
                elif param.dtype == ema_param.dtype and param.device == ema_param.device:
                    self._same_dtype_src.append(param.data)
                    self._same_dtype_ema.append(ema_param.data)
                else:
                    self._diff_dtype_pairs.append((param, ema_param))
        self._cache_key = self._compute_cache_key(new_model)

    def get_decay(self, optimization_step):
        """
        Compute the decay factor for the exponential moving average.
        """
        step = max(0, optimization_step - self.update_after_step - 1)
        value = 1 - (1 + step / self.inv_gamma) ** -self.power

        if step <= 0:
            return 0.0

        return max(self.min_value, min(value, self.max_value))

    @torch.no_grad()
    def step(self, new_model):
        self.decay = self.get_decay(self.optimization_step)
        if self._cache_key != self._compute_cache_key(new_model):
            self._rebuild_param_cache(new_model)

        one_minus_decay = 1.0 - self.decay
        if self._same_dtype_ema:
            # Single fused multi-tensor CUDA kernel instead of ~400 per-param Python launches
            torch._foreach_lerp_(self._same_dtype_ema, self._same_dtype_src, one_minus_decay)

        for param, ema_param in self._diff_dtype_pairs:
            ema_param.mul_(self.decay)
            ema_param.add_(param.data.to(dtype=ema_param.dtype), alpha=one_minus_decay)

        for param, ema_param in self._bn_pairs:
            ema_param.copy_(param.to(dtype=ema_param.dtype).data)

        self.optimization_step += 1
