import pickle

import pytest

import event_vision_sdk as ue


@pytest.mark.parametrize("kind", [ue.ReadError, ue.WriteError])
def test_exception_survives_a_pickle_round_trip(kind):
    assert kind.__module__ == "event_vision_sdk"
    back = pickle.loads(pickle.dumps(kind("broken file")))
    assert type(back) is kind and str(back) == "broken file"
    back = pickle.loads(pickle.dumps(kind(5, "broken file", "a.h5")))
    assert type(back) is kind and back.errno == 5 and back.filename == "a.h5"


class _Failing:
    def __len__(self):
        return 2

    def __getitem__(self, i):
        raise ue.ReadError("broken file")


def test_read_error_reaches_the_main_process_from_a_dataloader_worker():
    torch = pytest.importorskip("torch")
    loader = torch.utils.data.DataLoader(_Failing(), num_workers=1)
    with pytest.raises(ue.ReadError, match="broken file"):
        next(iter(loader))
