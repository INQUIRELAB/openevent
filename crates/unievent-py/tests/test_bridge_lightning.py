import pickle
import warnings

import numpy as np
import pytest
import event_vision_sdk as ue

torch = pytest.importorskip("torch", exc_type=ImportError)
L = pytest.importorskip("lightning", exc_type=ImportError)
from lightning.pytorch.utilities.model_helpers import is_overridden

import event_vision_sdk.torch as uet
from event_vision_sdk.lightning import EventDataModule


@pytest.fixture
def recording(tmp_path):
    rng = np.random.default_rng(3)
    n = 20_000
    events = ue.Events.from_arrays(rng.integers(0, 64, n), rng.integers(0, 64, n), rng.integers(0, 2, n),
                                   np.sort(rng.integers(0, 1_000_000, n)), (64, 64))
    path = tmp_path / "train.raw"
    ue.write_raw(str(path), events, format="evt3")
    return path


class Tiny(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)
        self.train_steps = 0
        self.val_steps = 0

    def features(self, batch):
        data = batch["data"]
        mask = data["mask"].float()
        mean_x = (data["x"].float() * mask).sum(1) / data["lengths"].clamp(min=1)
        return torch.stack([mean_x / 64, (data["p"].float() * mask).sum(1) / 1000], 1)

    def training_step(self, batch, index):
        self.train_steps += 1
        return self.linear(self.features(batch)).pow(2).mean()

    def validation_step(self, batch, index):
        self.val_steps += 1
        self.log("val_out", self.linear(self.features(batch)).mean(), batch_size=len(batch["index"]))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def fit(datamodule):
    model = Tiny()
    trainer = L.Trainer(max_epochs=1, limit_train_batches=3, accelerator="cpu", devices=1, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit(model, datamodule=datamodule)
    return model, trainer, [str(w.message) for w in caught]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_fit_one_epoch_without_val_split_skips_validation(recording, num_workers):
    datamodule = EventDataModule(recording, window_us=50_000, batch_size=4, num_workers=num_workers)
    model, trainer, messages = fit(datamodule)
    assert trainer.state.finished and trainer.current_epoch == 1
    assert model.train_steps == 3
    assert model.val_steps == 0 and not trainer.num_val_batches
    assert not any("Total length" in m for m in messages)


def test_fit_runs_validation_when_val_split_given(recording):
    datamodule = EventDataModule(recording, val=recording, window_us=50_000, batch_size=4)
    model, trainer, _ = fit(datamodule)
    assert trainer.state.finished
    batches = -(-len(datamodule.datasets["val"]) // 4)
    assert trainer.num_val_batches == [batches] and model.val_steps == 2 + batches
    assert "val_out" in trainer.callback_metrics


def test_missing_hooks_hidden_and_survive_pickle(recording):
    datamodule = EventDataModule(recording, test=uet.EventDataset(recording, n_events=1_000), batch_size=2)
    for module in (datamodule, pickle.loads(pickle.dumps(datamodule))):
        assert is_overridden("train_dataloader", module) and is_overridden("test_dataloader", module)
        assert not is_overridden("val_dataloader", module) and not is_overridden("predict_dataloader", module)
    datamodule.setup("test")
    assert set(datamodule.datasets) == {"test"}
    batch = next(iter(datamodule.test_dataloader()))
    assert batch["data"]["x"].shape == (2, 1_000)
