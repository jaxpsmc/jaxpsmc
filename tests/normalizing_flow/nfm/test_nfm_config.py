"""Contract tests for the scalar-token NFM-D configuration."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from jaxpsmc.normalizing_flow.nfm.config import NFMConfig


@pytest.fixture
def config():
    return NFMConfig(n_dim=5, channels=64, n_blocks=2, n_layers=3)


def test_defaults_and_architecture(config):
    assert (config.n_dim, config.channels, config.n_blocks, config.n_layers) == (
        5,
        64,
        2,
        3,
    )
    assert config.s_max == 0.1
    assert config.clip_range == 1.0


@pytest.mark.parametrize("args", [(0.2,), (0.2, 2.0)])
def test_controls_are_keyword_only(args):
    with pytest.raises(TypeError):
        NFMConfig(5, 64, 2, 3, *args)


@pytest.mark.parametrize("field", ["n_dim", "channels", "n_blocks", "n_layers"])
@pytest.mark.parametrize(
    "invalid", [0, -2, True, False, np.bool_(True), 2.0, 2.5, "2", None]
)
def test_architecture_rejects_nonpositive_or_noninteger_values(config, field, invalid):
    with pytest.raises(ValueError, match=rf"^{field} must be a positive integer$"):
        replace(config, **{field: invalid})


def test_architecture_accepts_numpy_integers_and_minimum_dimensions():
    config = NFMConfig(np.int64(1), np.int32(2), np.int32(1), np.int64(1))
    assert (config.n_dim, config.channels, config.n_blocks, config.n_layers) == (
        1,
        2,
        1,
        1,
    )


@pytest.mark.parametrize(
    ("channels", "heads"),
    [
        (2, 1),
        (62, 1),
        (64, 1),
        (126, 1),
        (128, 2),
        (190, 2),
        (192, 3),
        (198, 3),
        (252, 3),
        (256, 4),
        (260, 4),
    ],
)
def test_attention_head_transitions(config, channels, heads):
    assert replace(config, channels=channels).n_heads == heads


@pytest.mark.parametrize("channels", [63, 129, 195, 194, 254, 258])
def test_channels_require_evenness_and_head_divisibility(config, channels):
    # 195 is odd but divisible by its head count. 194 is even but indivisible.
    with pytest.raises(ValueError, match="channels must be even and divisible"):
        replace(config, channels=channels)


@pytest.mark.parametrize("field", ["s_max", "clip_range"])
@pytest.mark.parametrize(
    "invalid",
    [True, False, np.bool_(True), None, "0.5", 0.5 + 0j, np.nan, np.inf, -np.inf],
)
def test_controls_require_finite_real_values(config, field, invalid):
    with pytest.raises(ValueError, match=rf"^{field} must be finite$"):
        replace(config, **{field: invalid})


@pytest.mark.parametrize("value", [0, 1, np.float32(0.25)])
def test_scale_limit_accepts_endpoints_and_interior(config, value):
    assert replace(config, s_max=value).s_max == value


@pytest.mark.parametrize("value", [np.nextafter(0.0, -1.0), np.nextafter(1.0, 2.0)])
def test_scale_limit_rejects_values_just_outside_bounds(config, value):
    with pytest.raises(ValueError, match=r"^s_max must be in \[0, 1\]$"):
        replace(config, s_max=value)


@pytest.mark.parametrize("value", [0.0, -0.0, -0.01])
def test_clip_range_must_be_strictly_positive(config, value):
    with pytest.raises(ValueError, match=r"^clip_range must be positive$"):
        replace(config, clip_range=value)


@pytest.mark.parametrize("value", [np.nextafter(0.0, 1.0), np.float32(0.25), 2])
def test_clip_range_accepts_positive_reals(config, value):
    assert replace(config, clip_range=value).clip_range == value


@pytest.mark.parametrize(
    ("dimension", "steps", "cap", "stale_epochs"),
    [
        (1, 1, 10, 1),
        (2, 1, 10, 3),
        (3, 1, 10, 4),
        (4, 2, 20, 6),
        (5, 2, 20, 7),
        (32, 16, 160, 48),
        (33, 16, 160, 49),
    ],
)
def test_dimension_derived_schedule(config, dimension, steps, cap, stale_epochs):
    sized = replace(config, n_dim=dimension)
    assert (sized.mutation_steps, sized.mutation_cap, sized.stale_epochs) == (
        steps,
        cap,
        stale_epochs,
    )


def test_config_is_frozen_and_has_value_semantics(config):
    with pytest.raises(FrozenInstanceError):
        config.channels = 128

    equivalent = NFMConfig(5, 64, 2, 3, s_max=0.1, clip_range=1.0)
    assert config == equivalent
    assert hash(config) == hash(equivalent)
    assert config != replace(config, channels=128)
