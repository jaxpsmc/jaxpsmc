"""Tests for the static CDFlow architecture configuration."""

import unittest
from dataclasses import FrozenInstanceError, replace

from jaxpsmc.normalizing_flow.cdf.config import CDFlowConfig


class TestCDFlowConfig(unittest.TestCase):
    def test_defaults(self):
        config = CDFlowConfig(n_dim=1)

        self.assertEqual(
            (config.n_dim, config.n_steps, config.hidden_width), (1, 2, 32)
        )

    def test_explicit_architecture(self):
        config = CDFlowConfig(n_dim=7, n_steps=3, hidden_width=19)

        self.assertEqual(
            (config.n_dim, config.n_steps, config.hidden_width), (7, 3, 19)
        )

    def test_each_architecture_field_rejects_invalid_values(self):
        valid_fields = {"n_dim": 7, "n_steps": 3, "hidden_width": 19}
        invalid_values = (0, -1, True, False, 2.0, 1.5, "2", None)

        for field in valid_fields:
            for value in invalid_values:
                with self.subTest(field=field, value=value):
                    fields = {**valid_fields, field: value}
                    with self.assertRaisesRegex(
                        ValueError, "must be positive integers"
                    ):
                        CDFlowConfig(**fields)

    def test_all_architecture_fields_accept_one(self):
        config = CDFlowConfig(n_dim=1, n_steps=1, hidden_width=1)

        self.assertEqual((config.n_dim, config.n_steps, config.hidden_width), (1, 1, 1))

    def test_configuration_is_frozen(self):
        config = CDFlowConfig(n_dim=7)

        with self.assertRaises(FrozenInstanceError):
            config.n_steps = 3

    def test_equivalent_configurations_are_equal_and_hashable(self):
        config = CDFlowConfig(n_dim=7)
        equivalent = CDFlowConfig(n_dim=7, n_steps=2, hidden_width=32)

        self.assertEqual(config, equivalent)
        self.assertEqual(hash(config), hash(equivalent))
        for field, value in (("n_dim", 8), ("n_steps", 3), ("hidden_width", 33)):
            with self.subTest(field=field):
                self.assertNotEqual(config, replace(config, **{field: value}))
