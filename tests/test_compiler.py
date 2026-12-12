from __future__ import annotations

import unittest

from llmcf.compiler import _runtime_tensor_path


class CompilerTests(unittest.TestCase):
    def test_runtime_tensor_path(self) -> None:
        cases = [
            ("token_embd.weight", "Q6_K", "lm_head"),
            ("token_embd_norm.weight", "F32", "final_norm"),
            ("blk.0.attn_norm.weight", "F32", "rms0_weight"),
            ("blk.0.ffn_down.weight", "Q4_0", "ffn_down0"),
            ("blk.2.attn_q_norm.weight", "F32", "layers/002/attn_q_norm"),
            ("blk.10.attn_output.weight", "Q4_0", "layers/010/attn_out"),
            ("blk.15.shortconv.in_proj.weight", "Q4_0", "layers/015/shortconv_in"),
        ]
        for name, type_name, expected in cases:
            with self.subTest(name=name, type_name=type_name):
                self.assertEqual(_runtime_tensor_path(name, type_name), expected)

    def test_runtime_tensor_path_rejects_unknown_tensor(self) -> None:
        with self.assertRaisesRegex(ValueError, "unmapped"):
            _runtime_tensor_path("blk.7.unknown.weight", "Q4_0")
