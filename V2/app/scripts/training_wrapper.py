"""Run the existing ai-toolkit while capturing matched checkpoint pairs.

This integration must be validated against the actual Windows trainer before
being relied upon for production training. It does not modify ai-toolkit.
"""
import os
import runpy
import sys
# Explicit sibling imports also work with embedded Python and isolated mode.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path

import checkpoint_store
from training_outputs import remove_early_loras
from runtime_info import get_runtime_info


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: training_wrapper.py <ai-toolkit/run.py> <config.yaml>')
    entry, config = map(os.path.abspath, sys.argv[1:])
    root = os.path.dirname(entry)
    sys.path.insert(0, root)
    os.environ['DISABLE_TELEMETRY'] = 'YES'
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    from toolkit.accelerator import unwrap_model
    import torch

    original_save = BaseSDTrainProcess.save
    original_before_loop = BaseSDTrainProcess.hook_before_train_loop

    def equal_state(a, b):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.detach().cpu(), b.detach().cpu())
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
        return a == b

    def verify_resume_before_loop(self):
        wanted = os.environ.get('ZLORA_RESUME_STEP')
        if wanted:
            if int(self.step_num) != int(wanted):
                raise RuntimeError('恢复的训练步数不匹配，已停止')
            saved = torch.load(os.environ['ZLORA_RESUME_OPTIMIZER'], weights_only=True, map_location='cpu')
            try:
                optimizer = unwrap_model(self.optimizer)
                current = optimizer.state_dict()
            except Exception:
                optimizer = self.optimizer
                current = optimizer.state_dict()
            if not saved.get('state') or not equal_state(saved['state'], current.get('state', {})):
                raise RuntimeError('恢复的优化器状态不匹配，已停止')
            groups = saved.get('param_groups')
            if not isinstance(groups, list) or len(groups) != len(optimizer.param_groups):
                raise RuntimeError('恢复的优化器参数组不匹配，已停止')
            for original, current_group in zip(groups, optimizer.param_groups):
                for key in ('lr', 'initial_lr'):
                    if key in original:
                        current_group[key] = original[key]
            scheduler = torch.load(os.environ['ZLORA_RESUME_SCHEDULER'], weights_only=True, map_location='cpu')
            if self.lr_scheduler is None:
                raise RuntimeError('学习率调度器不存在，已停止')
            self.lr_scheduler.load_state_dict(scheduler)
            if not equal_state(scheduler, self.lr_scheduler.state_dict()):
                raise RuntimeError('学习率调度状态不匹配，已停止')
            print('已校验恢复的训练步数和优化器状态。数据顺序不保证与中断前完全一致。', flush=True)
        return original_before_loop(self)

    def save_with_checkpoint(self, step=None):
        result = original_save(self, step)
        if not self.accelerator.is_main_process:
            return result
        dataset = os.environ.get('ZLORA_DATASET')
        output = os.environ.get('ZLORA_TRAIN_OUTPUT')
        prefix = self.job.name + ('_LoRA' if self.named_lora else '')
        if dataset and output:
            try:
                saved_step = int(self.step_num if step is None else step)
                removed, failures = remove_early_loras(
                    dataset, output, self.save_root, prefix, saved_step, final=step is None,
                )
                if removed:
                    print(f'已清理本次任务早于 1000 步的 {len(removed)} 个 LoRA，'
                          f'释放 {sum(size for _, size in removed) / 1024**2:.1f} MiB，验证图保留。', flush=True)
                for error in failures:
                    print('早期 LoRA 清理失败：' + error, flush=True)
            except (OSError, ValueError) as error:
                print('早期 LoRA 清理失败：' + str(error), flush=True)
        total_steps = int(os.environ.get('ZLORA_TRAIN_STEPS', '0'))
        if step is None or (total_steps and int(step) >= total_steps):
            return result
        try:
            if self.optimizer is None or self.lr_scheduler is None:
                raise ValueError('优化器或学习率调度器不存在')
            if self.ema is not None:
                raise ValueError('当前实验性恢复不支持 EMA 权重')
            weight = Path(self.save_root) / f'{prefix}_{int(step):09d}.safetensors'
            try:
                state = unwrap_model(self.optimizer).state_dict()
            except Exception:
                state = self.optimizer.state_dict()
            runtime = get_runtime_info()
            checkpoint = checkpoint_store.capture(
                Path(os.environ['ZLORA_DATASET']), os.environ['ZLORA_JOB_ID'], int(step), weight,
                lambda path: torch.save(state, str(path)),
                lambda path: torch.save(self.lr_scheduler.state_dict(), str(path)),
                os.environ['ZLORA_RESOURCE_FINGERPRINT'],
                os.environ['ZLORA_SNAPSHOT'], runtime, os.environ['ZLORA_CONFIG_FINGERPRINT'])
            print('已保存权重与优化器配套断点：' + str(checkpoint), flush=True)
            try:
                checkpoint_store.prune_after_capture(Path(os.environ['ZLORA_DATASET']),
                                                     os.environ['ZLORA_JOB_ID'], int(step))
            except (OSError, ValueError) as error:
                print('最新断点已保存，旧断点未能清理：' + str(error), flush=True)
        except Exception as exc:
            # Existing training checkpoint stays intact, but it is not advertised
            # as a verified pair if this independent capture failed.
            print('配套断点未完成，不能安全续训：' + str(exc), flush=True)
        return result

    BaseSDTrainProcess.save = save_with_checkpoint
    BaseSDTrainProcess.hook_before_train_loop = verify_resume_before_loop
    sys.argv = [entry, config]
    runpy.run_path(entry, run_name='__main__')


if __name__ == '__main__':
    main()
