#!/usr/bin/env python3
"""Unit tests for the soft context trie and slot pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import slots  # noqa: E402
from router import NaiveBayesRouter  # noqa: E402
from soft_trie import ContextTrie, ROOT, TrieBundle  # noqa: E402


class SlotTests(unittest.TestCase):
    def test_extracts_and_canonicalizes_values(self) -> None:
        prompt = "Write a for loop in Luau that runs from 1 to 20 and prints every number."
        bindings = slots.extract_bindings(prompt)
        self.assertEqual(bindings.numbers, ("1", "20"))
        canonical = slots.canonicalize(prompt, bindings)
        self.assertIn("<num:0>", canonical)
        self.assertIn("<num:1>", canonical)
        self.assertNotIn(" 20 ", canonical)

    def test_same_template_for_new_value(self) -> None:
        first = slots.extract_bindings(
            "Write a for loop in Luau that runs from 1 to 20 and prints every number."
        )
        second = slots.extract_bindings(
            "Write a for loop in Luau that runs from 1 to 50 and prints every number."
        )
        text = "Write a for loop in Luau that runs from 1 to {value} and prints every number."
        self.assertEqual(
            slots.canonicalize(text.format(value=20), first),
            slots.canonicalize(text.format(value=50), second),
        )

    def test_code_literals_not_in_prompt_stay_literal(self) -> None:
        bindings = slots.extract_bindings(
            "Write a for loop that sums the first 50 elements of `values`."
        )
        canonical = slots.canonicalize_code(
            "for i = 1, 50 do\n    sum += values[i]\nend",
            bindings,
            slots.CodeVars({}, {}),
        )
        # `1` is not in the prompt and must survive; `values` and `50` are slots.
        self.assertIn("for i = 1, <num:0>", canonical)
        self.assertIn("<id:0>", canonical)

    def test_numbers_inside_backticks_are_not_copy_slots(self) -> None:
        bindings = slots.extract_bindings(
            "Given `scores = {5, 9, 12}`, count values above 80."
        )
        self.assertEqual(bindings.numbers, ("80",))
        canonical = slots.canonicalize_code(
            "for i = 1, #scores do end", bindings, slots.CodeVars({}, {})
        )
        self.assertIn("for i = 1, #<id:0>", canonical)

    def test_count_signature_separates_step_presence(self) -> None:
        no_step = slots.extract_bindings(
            "Write a loop from 1 to 50 and print every number."
        )
        step = slots.extract_bindings(
            "Write a loop from 1 to 50 with a step of 2 and print every number."
        )
        self.assertIn("<|nslots:2|>", slots.count_signature(no_step))
        self.assertIn("<|nslots:3|>", slots.count_signature(step))

    def test_repeated_value_roles_are_not_collapsed(self) -> None:
        prompt = "Show Luau code that counts from 2 to 6 with a step of 2."
        bindings = slots.extract_bindings(prompt)
        self.assertEqual(bindings.numbers, ("2", "6", "2"))
        self.assertIn("<num:2>", slots.canonicalize(prompt, bindings))
        canonical = slots.canonicalize_code(
            "for i = 2, 6, 2 do print(i) end",
            bindings,
            slots.CodeVars({}, {}),
        )
        self.assertIn("for i = <num:0>, <num:1>, <num:2>", canonical)

    def test_numbers_in_quoted_strings_are_not_copy_slots(self) -> None:
        bindings = slots.extract_bindings('Print "42" and then 7.')
        self.assertEqual(bindings.numbers, ("7",))

    def test_function_call_numbers_are_copyable(self) -> None:
        bindings = slots.extract_bindings(
            "Write `add`, then print `add(19, 11)`."
        )
        self.assertEqual(bindings.numbers, ("19", "11"))

    def test_string_whitespace_is_preserved(self) -> None:
        bindings = slots.extract_bindings('It should return "Hello, " .. who.')
        self.assertEqual(bindings.strings, ("Hello, ",))
        canonical = slots.canonicalize('return "Hello, " .. who', bindings)
        self.assertIn('"<str:0>"', canonical)

    def test_threshold_intents(self) -> None:
        self.assertEqual(
            slots.classify_intent(
                "Write a loop that sums the elements of `d` greater than 10."
            ),
            "sum_above",
        )
        self.assertEqual(
            slots.classify_intent(
                "Write a loop that counts how many elements of `n` are greater than 50."
            ),
            "count_above",
        )
        self.assertEqual(
            slots.classify_intent(
                "Count how many values are above 5 and also sums those elements."
            ),
            "countsum",
        )

    def test_intent_router(self) -> None:
        cases = {
            "Write a for loop that prints the numbers from 1 to 20.": "loop",
            "Write a for loop that sums every element of `votes`.": "sum",
            "Write a for loop that counts how many elements are greater than 50.": "count_above",
            "Write a for loop that finds the largest value.": "max",
            "Write a for loop that finds both the smallest and largest value.": "minmax",
            "Write a local function named `add` that returns their sum.": "function",
            "Write nested for loops that sum every element.": "nestedsum",
            "Build a new table `scaled` with every value doubled.": "transform",
        }
        for prompt, expected in cases.items():
            self.assertEqual(slots.classify_intent(prompt), expected, prompt)

    def test_code_vars_keep_loop_and_local_consistent(self) -> None:
        bindings = slots.extract_bindings(
            "Write a for loop that sums every element of `votes`."
        )
        code = (
            "local result = 0\n"
            "for cursor = 1, #votes do\n"
            "    result += votes[cursor]\n"
            "end\n"
            "print(result)"
        )
        code_vars = slots.extract_code_vars(code, bindings)
        canonical = slots.canonicalize_code(code, bindings, code_vars)
        self.assertIn("<var:local0>", canonical)
        self.assertIn("<var:loop0>", canonical)
        self.assertIn("<id:0>", canonical)
        self.assertNotIn("result", canonical)
        self.assertNotIn("cursor", canonical)

    def test_identifiers_after_a_dot_are_copyable(self) -> None:
        bindings = slots.extract_bindings(
            'Create a table with fields `name = "Ada"` and `age = 20`.'
        )
        self.assertEqual(bindings.identifiers, ("name", "age"))
        canonical = slots.canonicalize(
            "print(profile.name)\nprint(profile.age)", bindings
        )
        self.assertIn("<id:0>", canonical)
        self.assertIn("<id:1>", canonical)
        self.assertNotIn(".name", canonical)
        self.assertNotIn(".age", canonical)

    def test_identifiers_from_backticks(self) -> None:
        bindings = slots.extract_bindings(
            "Given `scores = {1, 2, 3}`, count values above 80."
        )
        self.assertIn("scores", bindings.identifiers)
        self.assertEqual(bindings.numbers, ("80",))
        canonical = slots.canonicalize_code(
            "for i = 1, #scores do end", bindings, slots.CodeVars({}, {})
        )
        self.assertIn("<id:0>", canonical)
        self.assertNotIn("<num:0>", canonical)


class RouterTests(unittest.TestCase):
    def test_learns_and_roundtrips(self) -> None:
        samples = {
            "for_sum_all": [
                "sum every element of the array and print the total",
                "add up all the values in the array",
            ],
            "for_count_above": [
                "count how many elements are greater than the threshold",
                "count the elements above the limit",
            ],
            "if_elseif_grade": [
                "print a letter grade for the score",
                "classify the score into a grade",
            ],
        }
        rows = [
            {"family": family, "instruction": instruction}
            for family, instructions in samples.items()
            for instruction in instructions
        ]
        router = NaiveBayesRouter().fit(rows)
        self.assertEqual(router.predict("sum every element"), "sum")
        self.assertEqual(router.predict("count elements greater than 10"), "count_above")
        self.assertEqual(router.predict("letter grade for the score"), "grade")
        restored = NaiveBayesRouter.from_state(router.to_state())
        self.assertEqual(restored.predict("sum every element"), "sum")


class TrieTests(unittest.TestCase):
    def test_backoff_and_extend(self) -> None:
        trie = ContextTrie(max_depth=3)
        trie.add_sequence([1, 2, 3, 1, 2, 4])
        trie.freeze()
        node = trie.find_node([1, 2])
        self.assertEqual(trie.context_tokens(node), (1, 2))
        self.assertEqual(set(trie.distribution(node)), {3, 4})
        extended = trie.extend(node, 3)
        self.assertEqual(trie.context_tokens(extended), (1, 2, 3))

    def test_sampling_uses_integer_counts(self) -> None:
        trie = ContextTrie(max_depth=2)
        trie.add_sequence([1, 2, 1, 2, 1, 2, 1, 3])
        trie.freeze()
        node = trie.find_node([1])
        weights = trie.distribution(node)
        self.assertEqual(weights, {2: 3, 3: 1})
        seen = [trie.sample(node, __import__("random").Random(seed)) for seed in range(200)]
        self.assertGreater(seen.count(2), seen.count(3))

    def test_prune_preserves_root_and_reachability(self) -> None:
        trie = ContextTrie(max_depth=3)
        for sequence in ([1, 2, 3, 4], [1, 2, 3, 5], [9, 8, 7, 6]):
            trie.add_sequence(sequence)
        trie.freeze()
        pruned = trie.prune(min_count=2)
        self.assertGreater(pruned.stats()["nodes"], 0)
        self.assertGreater(pruned.nodes[ROOT].count, 0)
        # Every non-root node must still be reachable from its parent.
        for index, node in enumerate(pruned.nodes):
            if index != ROOT:
                self.assertIn(index, pruned.nodes[node.parent].children.values())

    def test_lookahead_prefers_supported_path(self) -> None:
        trie = ContextTrie(max_depth=2)
        # After context [1], token 2 is common but leads nowhere in the trie;
        # token 3 is rarer but has a strong continuation.
        trie.add_sequence([1, 2])
        trie.add_sequence([1, 2])
        trie.add_sequence([1, 3, 4])
        trie.add_sequence([1, 3, 4])
        trie.freeze()
        node = trie.find_node([1])
        ranked = trie.rank_next(node, depth=2, beam=8, branch=8)
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][0], 3)

    def test_bundle_roundtrip_and_routing(self) -> None:
        bundle = TrieBundle(max_depth=2)
        bundle.add("sum", [1, 2, 3])
        bundle.add("count", [4, 5, 6])
        bundle.freeze()
        restored = TrieBundle.from_state(bundle.to_state())
        sum_trie = restored.get("sum")
        count_trie = restored.get("count")
        self.assertEqual(
            sum_trie.distribution(sum_trie.find_node([1, 2])), {3: 1}
        )
        self.assertEqual(
            count_trie.distribution(count_trie.find_node([4, 5])), {6: 1}
        )

    def test_prune_keeps_unigram(self) -> None:
        trie = ContextTrie(max_depth=2)
        trie.add_sequence([1, 2, 3])
        trie.freeze()
        pruned = trie.prune(min_count=1)
        # The unigram predicts next tokens, so token 1 is never in it.
        self.assertEqual(pruned.distribution(ROOT), {2: 1, 3: 1})


if __name__ == "__main__":
    unittest.main()
