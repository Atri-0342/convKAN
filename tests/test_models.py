import math
import torch
from models import ImageNet, freeze_features
from kan_layer import count_params


def test_all_kinds_output_shape():
    x = torch.randn(4, 1, 28, 28)
    for kind in ["ref", "ref_bn", "a1", "a2"]:
        assert ImageNet(kind)(x).shape == (4, 10), kind


def test_flatten_is_400():
    assert ImageNet("ref").features(torch.randn(2, 1, 28, 28)).shape == (2, 400)


def test_reference_cnn_param_count():
    # conv1 72+8, conv2 1152+16, linear 4000+10
    assert count_params(ImageNet("ref")) == 80 + 1168 + 4010


def test_kan_head_has_more_params_than_linear_head():
    assert count_params(ImageNet("a1")) > count_params(ImageNet("ref_bn"))


def test_grid_outside_fraction_range():
    m = ImageNet("a1").eval()
    f = m.grid_outside_fraction(torch.randn(16, 1, 28, 28))
    assert 0.0 <= f <= 1.0
    assert math.isnan(ImageNet("ref").grid_outside_fraction(torch.randn(2, 1, 28, 28)))   # no KAN head -> nan


def test_freeze_features_only_freezes_cnn():
    m = ImageNet("a1"); freeze_features(m)
    assert all(not p.requires_grad for p in m.features.parameters())
    assert all(p.requires_grad for p in m.head.parameters())


def test_a1_backward_runs():
    m = ImageNet("a1")
    m(torch.randn(8, 1, 28, 28)).sum().backward()
    assert m.head.layers[0].spline_weight.grad is not None


def test_mlp_controls_match_kan_param_counts_within_1_percent():
    for mlp, kan in [("mlp1", "a1"), ("mlp2", "a2")]:
        pm, pk = count_params(ImageNet(mlp)), count_params(ImageNet(kan))
        assert abs(pm - pk) / pk < 0.01, (mlp, pm, pk)
    x = torch.randn(4, 1, 28, 28)
    assert ImageNet("mlp1")(x).shape == (4, 10) and ImageNet("mlp2")(x).shape == (4, 10)


def test_approach_b_shapes_and_param_counts():
    x = torch.randn(4, 1, 28, 28)
    for kind in ["b1", "b2", "b1s", "cnn_wide"]:
        assert ImageNet(kind)(x).shape == (4, 10), kind
    assert count_params(ImageNet("b1")) == 15874
    assert count_params(ImageNet("b2")) == 47864
    assert count_params(ImageNet("b1s")) == 5350


def test_size_controls_for_b():
    ref = count_params(ImageNet("cnn_wide")), count_params(ImageNet("b1"))
    assert abs(ref[0] - ref[1]) / ref[1] < 0.01, ref
    assert abs(count_params(ImageNet("b1s")) - count_params(ImageNet("ref"))) / count_params(ImageNet("ref")) < 0.03


def test_b_models_have_no_relu():
    for kind in ["b1", "b2", "b1s"]:
        assert not any(isinstance(m, torch.nn.ReLU) for m in ImageNet(kind).modules()), kind


def test_outside_fraction_for_b_models():
    for kind in ["b1", "b2"]:
        m = ImageNet(kind).eval()
        f = m.grid_outside_fraction(torch.randn(8, 1, 28, 28))
        assert 0.0 <= f <= 1.0, kind
