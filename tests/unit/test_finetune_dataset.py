"""Mic evaluation must change samples reproducibly without SpecAugment."""

import random
from typing import cast

import numpy as np
import pandas as pd
import torch

from models.cough_detector.finetune_dataset import (
    FineTuneDataset,
    create_finetune_loaders,
)


def test_test_augmentation_is_real_and_repeatable(tmp_path):
    mel = np.random.default_rng(1).normal(-30, 5, (128, 94)).astype(np.float32)
    np.save(tmp_path / "sample.npy", mel)
    df = pd.DataFrame([{"mel_path": "sample.npy", "is_cough": True}])
    clean = FineTuneDataset(df, tmp_path, split="test", augment_prob=1.0)
    augmented = FineTuneDataset(
        df,
        tmp_path,
        split="test",
        augment_prob=1.0,
        augment_splits=("test",),
        augmentation_seed=42,
    )
    state = random.getstate()
    np_state = cast(tuple, np.random.get_state())
    tensor, label = augmented[0]
    assert not torch.allclose(clean[0][0], tensor)
    torch.testing.assert_close(augmented[0][0], tensor, atol=0, rtol=0)
    assert label == clean[0][1]
    assert augmented.spec_augment is None
    assert random.getstate() == state
    np.testing.assert_array_equal(cast(tuple, np.random.get_state())[1], np_state[1])


def test_loader_forwards_requested_augmentation_splits(tmp_path):
    np.save(
        tmp_path / "sample.npy",
        np.random.default_rng(2).normal(size=(128, 94)).astype(np.float32),
    )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "subject_id": f"s{i}",
                "is_silent": False,
                "is_cough": bool(i % 2),
                "mel_path": "sample.npy",
            }
            for i in range(20)
        ]
    ).to_csv(manifest, index=False)
    loaders = create_finetune_loaders(
        manifest,
        tmp_path,
        batch_size=2,
        num_workers=0,
        augment_prob=1.0,
        augment_splits=("test",),
    )
    test_ds, val_ds, train_ds = (
        cast(FineTuneDataset, loaders[name].dataset)
        for name in ("test", "val", "train")
    )
    assert test_ds.mic_augment is not None
    assert test_ds.spec_augment is None
    assert val_ds.mic_augment is None
    assert train_ds.mic_augment is None
