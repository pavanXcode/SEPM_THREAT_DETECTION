"""Stage sequence predictors: first-order Markov baseline and PyTorch LSTM."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

STAGES_VOCAB: tuple[str, ...] = (
    "<pad>",
    "recon",
    "brute_force",
    "login",
    "lateral_movement",
    "exfiltration",
    "phishing_click",
    "beacon",
    "mass_file_access",
    "staging",
    "slow_upload",
    "probe",
    "flood",
    "none",
)


def build_stage_sequences(
    host_stage_lists: list[list[str]],
    seq_len: int = 4,
) -> tuple[list[list[str]], list[str]]:
    """Build (input_seq, next_stage) pairs from per-host time-ordered stage lists."""
    inputs: list[list[str]] = []
    targets: list[str] = []
    for seq in host_stage_lists:
        # Collapse consecutive identical stages into stage transitions
        collapsed: list[str] = []
        for st in seq:
            if st == "benign":
                continue
            if not collapsed or collapsed[-1] != st:
                collapsed.append(st)
        if not collapsed:
            continue
        collapsed.append("none")
        for i in range(1, len(collapsed)):
            ctx = collapsed[max(0, i - seq_len) : i]
            inputs.append(ctx)
            targets.append(collapsed[i])
    return inputs, targets


class MarkovStagePredictor:
    """First-order Markov chain baseline over stage transitions."""

    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.global_counts: Counter[str] = Counter()

    def fit(self, inputs: list[list[str]], targets: list[str]) -> MarkovStagePredictor:
        for seq, tgt in zip(inputs, targets, strict=True):
            prev = seq[-1]
            self.counts[prev][tgt] += 1
            self.global_counts[tgt] += 1
        return self

    def predict_proba(self, seq: list[str]) -> dict[str, float]:
        if not seq:
            return {"none": 1.0}
        prev = seq[-1]
        cnt = self.counts.get(prev)
        if not cnt:
            total = sum(self.global_counts.values()) or 1
            return {k: v / total for k, v in self.global_counts.items()} or {"none": 1.0}
        total = sum(cnt.values())
        return {k: v / total for k, v in cnt.items()}


class _LSTMNet(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 16, hidden_dim: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        _, (h, _) = self.lstm(e)
        return self.fc(h[-1])


class LSTMStagePredictor:
    """PyTorch LSTM (Embedding -> 1 LSTM layer -> Softmax) next-stage predictor."""

    def __init__(self, seq_len: int = 4, seed: int = 42) -> None:
        self.seq_len = seq_len
        self.seed = seed
        self.vocab = list(STAGES_VOCAB)
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        torch.manual_seed(seed)
        self.net = _LSTMNet(len(self.vocab))

    def _encode_batch(self, inputs: list[list[str]]) -> torch.Tensor:
        arr = np.zeros((len(inputs), self.seq_len), dtype=np.int64)
        for i, seq in enumerate(inputs):
            trimmed = seq[-self.seq_len :]
            offset = self.seq_len - len(trimmed)
            for j, st in enumerate(trimmed):
                arr[i, offset + j] = self.stoi.get(st, self.stoi["none"])
        return torch.from_numpy(arr)

    def fit(
        self,
        inputs: list[list[str]],
        targets: list[str],
        epochs: int = 35,
        lr: float = 0.01,
    ) -> LSTMStagePredictor:
        x = self._encode_batch(inputs)
        y = torch.tensor([self.stoi.get(t, self.stoi["none"]) for t in targets], dtype=torch.long)
        ds = TensorDataset(x, y)
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=32, shuffle=True, generator=gen)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        self.net.train()
        for _ in range(epochs):
            for bx, by in loader:
                opt.zero_grad()
                logits = self.net(bx)
                loss = loss_fn(logits, by)
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, seq: list[str]) -> dict[str, float]:
        self.net.eval()
        x = self._encode_batch([seq])
        with torch.no_grad():
            logits = self.net(x)[0]
            probs = torch.softmax(logits, dim=0).numpy()
        out: dict[str, float] = {}
        for idx, stage in enumerate(self.vocab):
            if idx == 0:
                continue
            p = float(probs[idx])
            if p >= 0.01:
                out[stage] = round(p, 4)
        return out or {"none": 1.0}
