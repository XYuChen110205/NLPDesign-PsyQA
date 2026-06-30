import torch

class WarmupScheduler:
    def __init__(self, optimizer, d_model, warmup_steps, factor=1.0):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self._step = 0
        self._rate = 0

    def step(self):
        self._step += 1
        self._rate = self.factor * (self.d_model ** -0.5) * min(self._step ** -0.5, self._step * self.warmup_steps ** -1.5)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self._rate

    def get_lr(self):
        return self._rate
