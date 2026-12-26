"""get_ecg_loaders wiring, with a stand-in for the PTB-XL files."""

from __future__ import annotations

import engram.data.ecg as ecg
import torch
from torch.utils.data import Dataset


class _FakePTBXL(Dataset):
    calls: list[tuple[str, dict]] = []

    def __init__(self, root, split, **kw):
        self.calls.append((split, kw))

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return torch.zeros(8, 12), torch.tensor(0)


def test_loaders_build_and_pass_normalize_eps(monkeypatch):
    monkeypatch.setattr(ecg, "PTBXLDataset", _FakePTBXL)
    monkeypatch.setattr(_FakePTBXL, "calls", [])
    train, val, test = ecg.get_ecg_loaders(
        "unused", batch_size=2, num_workers=0, normalize_eps=1e-5, pin_memory=False
    )
    assert [split for split, _ in _FakePTBXL.calls] == ["train", "val", "test"]
    assert all(kw["normalize_eps"] == 1e-5 for _, kw in _FakePTBXL.calls)
    x, y = next(iter(train))
    assert x.shape == (2, 8, 12) and y.shape == (2,)
