"""Optimizer step for segmentors that already backward each view themselves.

mmcv's ``OptimizerHook`` zeroes gradients and backpropagates
``outputs['loss']``. FSDR, AdvStyle, and TLDR accumulate several views
inside ``train_step``, so this hook only clips and steps.
"""

from typing import Optional

from mmcv.runner import HOOKS, Hook
from torch.nn.utils import clip_grad


def unwrap_model(runner):
    model = runner.model
    return model.module if hasattr(model, 'module') else model


@HOOKS.register_module()
class SequentialStepHook(Hook):
    def __init__(self, grad_clip: Optional[dict] = None):
        self.grad_clip = grad_clip

    def before_train_iter(self, runner):
        # Completed iterations. Restored by the runner on resume, so spectrum
        # learning and TLDR annealing follow the real schedule.
        unwrap_model(runner).train_iter = int(runner.iter)

    def after_train_iter(self, runner):
        if self.grad_clip is not None:
            params = [
                param for param in runner.model.parameters()
                if param.requires_grad and param.grad is not None
            ]
            if params:
                grad_norm = clip_grad.clip_grad_norm_(params, **self.grad_clip)
                runner.log_buffer.update(
                    {'grad_norm': float(grad_norm)},
                    runner.outputs['num_samples'])
        runner.optimizer.step()
        runner.optimizer.zero_grad()
