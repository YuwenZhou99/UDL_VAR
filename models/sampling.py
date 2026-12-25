import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class ScaleSampling:
    """Interpolate temperature by scale progress or per-image normalized entropy."""
    start: float = 1.0
    end: float = 1.0
    by_entropy: bool = False
    final_k: Optional[int] = None

    def __post_init__(self):
        if not all(math.isfinite(t) and t > 0 for t in (self.start, self.end)):
            raise ValueError('Temperatures must be finite and positive')
        if self.final_k is not None and self.final_k < 1:
            raise ValueError('final_k must be positive')

    def apply(self, logits, ratio, top_k, pn, trace=None):
        # Measure post-CFG uncertainty before temperature and truncation.
        if self.by_entropy or trace is not None:
            logp = torch.log_softmax(logits.float(), dim=-1)
            entropy = -(logp.exp() * logp).sum(-1).mean(-1) / math.log(logits.size(-1))
            entropy = entropy.clamp(0, 1)
        progress = entropy if self.by_entropy else logits.new_full((len(logits),), ratio)
        temp = self.start + (self.end - self.start) * progress
        if self.final_k is not None:
            top_k = round(top_k + (self.final_k - top_k) * ratio)
        if trace is not None:
            for i, (h, t) in enumerate(zip(entropy.tolist(), temp.tolist())):
                trace.append(dict(image=i, scale=pn, entropy=h, temperature=t, top_k=top_k))
        if self.start == self.end == 1:
            return logits, top_k
        return logits / temp[:, None, None], top_k
