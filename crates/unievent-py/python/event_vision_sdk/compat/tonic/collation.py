"""``PadTensors``: zero-pads samples along their first axis to the longest in the batch (needs PyTorch)."""

__all__ = ["PadTensors"]


class PadTensors:
    def __init__(self, batch_first=True):
        self.batch_first = batch_first

    def __call__(self, batch):
        import torch
        longest = max(sample.shape[0] for sample, _ in batch)
        samples, targets = [], []
        target = None
        for sample, target in batch:
            sample = sample if isinstance(sample, torch.Tensor) else torch.tensor(sample)
            target = target if isinstance(target, torch.Tensor) else torch.tensor(target)
            if sample.is_sparse:
                sample.sparse_resize_((longest, *sample.shape[1:]), sample.sparse_dim(), sample.dense_dim())
            else:
                sample = torch.cat((sample, torch.zeros(longest - sample.shape[0], *sample.shape[1:], device=sample.device)))
            samples.append(sample)
            targets.append(target)
        stacked = torch.stack(samples, 0 if self.batch_first else 1)
        if targets[0].dim() > 1:
            return stacked, torch.stack(targets, 0 if self.batch_first else -1)
        return stacked, torch.tensor(targets, device=target.device)
