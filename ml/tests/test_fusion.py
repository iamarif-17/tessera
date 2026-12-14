import pytest

torch = pytest.importorskip("torch")

from tessera_ml.fusion import FusionModel  # noqa: E402


@pytest.mark.parametrize("mode", ["image", "text", "concat", "gated"])
def test_forward_shapes(mode):
    m = FusionModel(512, 512, {"category": 40, "color": 12}, mode=mode)
    out = m(torch.randn(8, 512), torch.randn(8, 512))
    assert out["category"].shape == (8, 40)
    assert out["color"].shape == (8, 12)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        FusionModel(4, 4, {"a": 2}, mode="nope")
