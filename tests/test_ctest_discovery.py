#!/usr/bin/env python3
"""Mutate identity/owner sets rather than blessing a replacement aggregate count."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_ctest_discovery import declared_inventory, validate_discovery


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.expected = {"test_cg_contract": "test_cg_contract",
                         "test_iterative": "test_iterative", "cg_contract_iterative": "test_cg_contract"}
        self.document = {"tests": [{"name": name, "command": [f"C:\\build\\Release\\{owner}.exe"]}
                                   for name, owner in self.expected.items()]}

    def test_accepts_declared_identity_and_owner(self):
        self.assertEqual(validate_discovery(self.document, self.expected, True), 3)
        inventory = declared_inventory()
        self.assertEqual(inventory["cg_contract_iterative"], "test_cg_contract")
        self.assertEqual(inventory["minres_contract_handles"], "test_iterative")

    def test_equal_count_cannot_hide_missing_identity(self):
        self.document["tests"][0]["name"] = "unowned_test"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            validate_discovery(self.document, self.expected)

    def test_focused_labels_derive_exact_alias_identity_and_owner(self):
        cg = declared_inventory(label="cg_contract")
        self.assertEqual(cg, {"cg_contract_iterative": "test_cg_contract",
                              "cg_contract_block": "test_block_solvers",
                              "cg_contract_threads": "test_threads"})
        self.assertEqual(declared_inventory(label="minres_contract")["minres_contract_handles"],
                         "test_iterative")
        with self.assertRaisesRegex(ValueError, "declared label"):
            declared_inventory(label="unregistered")

    def test_duplicate_rejects(self):
        self.document["tests"].append(copy.deepcopy(self.document["tests"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_discovery(self.document, self.expected)

    def test_wrong_alias_command_rejects(self):
        self.document["tests"][-1]["command"] = ["/build/test_iterative"]
        with self.assertRaisesRegex(ValueError, "wrong executable owner"):
            validate_discovery(self.document, self.expected)

    def test_missing_executable_is_explicit(self):
        del self.document["tests"][0]["command"]
        validate_discovery(self.document, self.expected)
        with self.assertRaisesRegex(ValueError, "missing built"):
            validate_discovery(self.document, self.expected, True)

    def test_disabled_test_cannot_satisfy_required_identity(self):
        self.document["tests"][0]["properties"] = [{"name": "DISABLED", "value": True}]
        with self.assertRaisesRegex(ValueError, "disabled declared"):
            validate_discovery(self.document, self.expected)


if __name__ == "__main__":
    unittest.main()
