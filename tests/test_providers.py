import json
import unittest
import tempfile
from pathlib import Path

from llmcf.generator import (
    DEFAULT_FAST_Q4_STEPS_PER_TICK,
    DEFAULT_STEPS_PER_TICK,
    PackPaths,
    configure_bos_embedding_runtime,
    configure_rms0_runtime,
    configure_shortconv0_in_runtime,
    configure_shortconv0_out_runtime,
    configure_shortconv0_mix_runtime,
    configure_ffn0_runtime,
    configure_quant_matvec_runtime,
    configure_shortconv_layer_runtime,
    configure_attention_layer_runtime,
    configure_lm_head_runtime,
    configure_generation_runtime,
    configure_prefill_runtime,
    configure_tokenizer_runtime,
    configure_rope_table_runtime,
    configure_minecraft_input_runtime,
    configure_token_embedding_runtime,
    generate_kernel_pack,
)
from llmcf.providers import (
    matrix_row_provider,
    q4_0_term,
    q2k_dot_provider,
    q2k_quant,
    q6k_value,
    quant_dot_provider,
    quant_row_dot_provider,
    rms_apply_provider,
    rms_l2_provider,
    rms_scale_provider,
    shortconv_mix_provider,
    shortconv_state_provider,
    swiglu_provider,
)


def count_storage_providers(value):
    if isinstance(value, dict):
        return int(value.get("type") == "minecraft:storage") + sum(
            count_storage_providers(child) for child in value.values()
        )
    if isinstance(value, list):
        return sum(count_storage_providers(child) for child in value)
    return 0


class ProviderTests(unittest.TestCase):
    def test_pack_targets_java_26_3_release(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, kernel_widths=(256,))
            pack = json.loads((paths.root / "pack.mcmeta").read_bytes())["pack"]
        self.assertEqual(pack["min_format"], [121, 0])
        self.assertEqual(pack["max_format"], [121, 0])

    def test_progress_bossbar_tracks_token_and_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            load = (paths.functions / "load.mcfunction").read_text()
            tick = (paths.functions / "tick.mcfunction").read_text().splitlines()
            ui = (paths.functions / "ui" / "tick.mcfunction").read_text()
            lm_head_ui = (paths.functions / "ui" / "lm_head.mcfunction").read_text()
        self.assertIn("scoreboard objectives add lfm.ui dummy", load)
        self.assertIn("schedule function lfm:ui/tick 1t replace", load)
        self.assertNotIn("function lfm:ui/tick", tick)
        self.assertEqual(ui.splitlines()[0], "schedule function lfm:ui/tick 10t replace")
        self.assertIn("bossbar lfm:inference value", ui)
        self.assertIn('Token ","color":"light_purple"', ui)
        self.assertIn("#layer", ui)
        self.assertIn("matches 17..", ui)
        self.assertIn("Output token", lm_head_ui)
        self.assertIn("Vocab", lm_head_ui)

    def test_top_level_tick_batches_runtime_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            tick = (paths.functions / "tick.mcfunction").read_text().splitlines()
            fast = (paths.functions / "runtime" / "tick_fast.mcfunction").read_text()
            run_batch = (paths.functions / "runtime" / "run_batch.mcfunction").read_text()
        self.assertEqual(tick.count('execute if data storage lfm:job {state:"running"} run function lfm:runtime/tick'), 1)
        self.assertEqual(
            sum("runtime/run_batch with storage lfm:job" in line for line in tick),
            1,
        )
        self.assertEqual(fast, "$return run function lfm:runtime/dispatch_fast/$(phase)\n")
        self.assertEqual(run_batch, "$return run function lfm:runtime/batch/$(batch_steps)\n")

    def test_matrix_batch_excludes_loads_and_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_bos_embedding_runtime(paths, total_work=4096, next_phase="rms0_load")
            configure_rms0_runtime(paths, next_phase="shortconv0_in_load")
            configure_shortconv0_in_runtime(paths)
            fast = (paths.functions / "runtime" / "tick_fast.mcfunction").read_text()
            row = (paths.functions / "runtime" / "dispatch_fast" / "shortconv0_in.mcfunction").read_text()
            load = (paths.functions / "runtime" / "dispatch_fast" / "shortconv0_in_load.mcfunction").read_text()
            rms = (paths.functions / "runtime" / "dispatch_fast" / "rms0_apply.mcfunction").read_text()
            classifier = (paths.functions / "runtime" / "classify" / "shortconv0_in.mcfunction").read_text()
            batch = (paths.functions / "runtime" / "batch" / f"{DEFAULT_STEPS_PER_TICK - 1}.mcfunction").read_text()
        self.assertIn("dispatch_fast/$(phase)", fast)
        self.assertIn("lfm:runtime/shortconv0_in/row", row)
        self.assertEqual(load, "return 0\n")
        self.assertEqual(rms, "return 0\n")
        self.assertIn("batchable set value 1b", classifier)
        self.assertIn(f"batch_steps set value {DEFAULT_STEPS_PER_TICK - 1}", classifier)
        self.assertEqual(batch.count("function lfm:runtime/tick_fast"), DEFAULT_STEPS_PER_TICK - 1)

    def test_q4_2048_rows_use_fast_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_shortconv0_in_runtime(paths, kind="Q4_0")
            configure_shortconv0_out_runtime(paths, kind="Q4_0")
            classifiers = [
                (paths.functions / "runtime" / "classify" / f"{phase}.mcfunction").read_text()
                for phase in ("shortconv0_in", "shortconv0_out")
            ]
            batch = (paths.functions / "runtime" / "batch" / f"{DEFAULT_FAST_Q4_STEPS_PER_TICK - 1}.mcfunction").read_text()
        for classifier in classifiers:
            self.assertIn(f"batch_steps set value {DEFAULT_FAST_Q4_STEPS_PER_TICK - 1}", classifier)
        self.assertEqual(batch.count("function lfm:runtime/tick_fast"), DEFAULT_FAST_Q4_STEPS_PER_TICK - 1)

    def test_weight_budget_limits_writes_after_loading_the_current_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, kernel_widths=(256,))
            configure_bos_embedding_runtime(paths)
            configure_shortconv0_in_runtime(paths, kind="Q4_0")
            runtime = paths.functions / "runtime"
            fill = (runtime / "weights/fill.mcfunction").read_text()
            tick = (runtime / "tick.mcfunction").read_text()
            loader = (runtime / "shortconv0_in/load/16.mcfunction").read_text()
            reset = (paths.functions / "api/reset.mcfunction").read_text()
        self.assertLess(fill.index("set from entity"), fill.index("matches 128.."))
        self.assertLess(fill.index("matches 128.."), fill.index("$(id) page set"))
        self.assertIn("matches 6000.. run scoreboard players reset #weight_pages", tick)
        self.assertNotIn("#weight_pages", reset)
        self.assertIn("lfm_w_shortconv0_in_1:p16", loader)
        self.assertLess(loader.index("weights/error"), loader.index("phase set"))

    def test_tick_batch_size_must_be_positive(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_kernel_pack(directory, steps_per_tick=0)
            with self.assertRaises(ValueError):
                generate_kernel_pack(directory, fast_q4_steps_per_tick=0)

    def test_reset_clears_conversation_control_state(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            reset = (paths.functions / "api" / "reset.mcfunction").read_text()
        self.assertIn("data remove storage lfm:prefill active", reset)
        self.assertIn("data remove storage lfm:prefill queue", reset)
        self.assertIn("data remove storage lfm:generation active", reset)
        self.assertIn("data remove storage lfm:generation token_ids", reset)

    def test_supported_widths(self):
        for width in (32, 64, 128, 256):
            provider = q2k_dot_provider(width)
            self.assertEqual(provider["type"], "minecraft:add")

    def test_q2_dot_supports_activation_offset(self):
        provider = repr(q2k_dot_provider(32, activation_path="normalized", activation_offset=256))
        self.assertIn("normalized[256]", provider)
        self.assertIn("normalized[287]", provider)

    def test_quant_paths_stay_in_qs_words(self):
        provider = repr(q2k_quant(255))
        self.assertIn("weight.qs[15]", provider)
        self.assertIn("minecraft:floor_mod", provider)

    def test_all_observed_quant_types(self):
        for kind in ("Q4_0", "Q2_K", "Q3_K", "Q6_K"):
            provider = repr(quant_dot_provider(kind, 32))
            self.assertIn("weight.d", provider)
            self.assertIn("activation[31]", provider)

    def test_q4_0_term_reads_preunpacked_signed_quant(self):
        low = repr(q4_0_term(32))
        high = repr(q4_0_term(63))
        self.assertIn("weight.d[1]", low)
        self.assertIn("weight.q[32]", low)
        self.assertIn("weight.q[63]", high)
        self.assertNotIn("minecraft:floor_div", high)

    def test_q4_dot_factors_block_scales(self):
        provider = quant_dot_provider("Q4_0", 256)
        self.assertEqual(count_storage_providers(provider), 521)
        self.assertNotIn("minecraft:floor_div", repr(provider))
        self.assertNotIn("minecraft:floor_mod", repr(provider))

    def test_q6_dot_factors_tensor_and_lane_scales(self):
        provider = quant_dot_provider("Q6_K", 256)
        self.assertEqual(count_storage_providers(provider), 786)

    def test_quant_row_provider_reads_every_row_block(self):
        provider = repr(quant_row_dot_provider("Q4_0", 1024, "normalized"))
        self.assertIn("weight_row.blocks[0].q", provider)
        self.assertIn("weight_row.blocks[3].q", provider)
        self.assertIn("normalized[1023]", provider)
        self.assertNotIn("row_acc", provider)

    def test_flat_rows_keep_reduction_groups_and_signed_values(self):
        for kind, groups in (("Q4_0", 8), ("Q6_K", 16)):
            provider = matrix_row_provider(kind, 512, "x")
            self.assertEqual(len(provider["inputs"]), 2)
            last = provider["inputs"][1]
            if kind == "Q6_K":
                self.assertEqual(last["inputs"][0]["path"], "d[1]")
                last = last["inputs"][1]
            self.assertEqual(len(last["inputs"]), groups)
            term = last["inputs"][-1]["inputs"][1]["inputs"][-1]
            self.assertEqual([item["path"] for item in term["inputs"]], ["x[511]", "q[511]"])
            self.assertNotIn("floor_div", repr(provider))

    def test_q6_value_has_no_activation_dependency(self):
        provider = repr(q6k_value(255))
        self.assertIn("weight.qh[15]", provider)
        self.assertNotIn("activation", provider)

    def test_q6_value_rejects_out_of_range_lane(self):
        with self.assertRaises(ValueError):
            q6k_value(256)

    def test_bos_runtime_uses_parser_supported_data_modify_forms(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = PackPaths(Path(directory))
            configure_bos_embedding_runtime(paths)
            append = (paths.functions / "runtime" / "embedding" / "append_block.mcfunction").read_text()
            final_block = (paths.functions / "runtime" / "embedding" / "block_7.mcfunction").read_text()
        self.assertNotIn("append set compute", append)
        self.assertIn("activation append compute default float", append)
        self.assertNotIn("lfm:scratch scalar", append)
        self.assertNotIn("data merge storage lfm:job result", final_block)

    def test_rms_providers(self):
        l2 = rms_l2_provider(4)
        self.assertEqual(l2["type"], "minecraft:length")
        self.assertEqual(len(l2["inputs"]), 4)
        self.assertIn("minecraft:sqrt", repr(rms_scale_provider(4)))
        self.assertIn("rms0.weight.values[3]", repr(rms_apply_provider(3)))

    def test_rms_runtime_is_chunked(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = PackPaths(Path(directory))
            configure_bos_embedding_runtime(paths, total_work=4096, next_phase="rms0_load")
            configure_rms0_runtime(paths)
            block = (paths.functions / "runtime" / "rms0" / "block_0.mcfunction").read_text()
            dispatch = (paths.functions / "runtime" / "dispatch" / "rms0_load.mcfunction").read_text()
        self.assertEqual(block.count(" append compute "), 256)
        self.assertNotIn("lfm:scratch scalar", block)
        self.assertIn("lfm:runtime/rms0/load", dispatch)

    def test_shortconv_matvec_runtime_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = PackPaths(Path(directory))
            configure_bos_embedding_runtime(paths, total_work=4096, next_phase="rms0_load")
            configure_rms0_runtime(paths, next_phase="shortconv0_in_load")
            configure_shortconv0_in_runtime(paths)
            row = (paths.functions / "runtime" / "shortconv0_in" / "row.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "shortconv0_in" / "load.mcfunction").read_text()
            loader_count = len(list((paths.functions / "runtime" / "shortconv0_in" / "load").glob("*.mcfunction")))
        self.assertEqual(row.count("row_acc set compute"), 1)
        self.assertIn("matrix.rows[-1]", row)
        self.assertNotIn("increment_chunk_row", row)
        self.assertIn("unless data storage lfm:scratch matrix.rows[-1]", row)
        self.assertIn("load_selected with storage lfm:job", loader)
        self.assertEqual(loader_count, 24)
        self.assertIn("shortconv0.in_proj set value []", loader)

    def test_shortconv_mix_layout(self):
        state = repr(shortconv_state_provider(7))
        mixed = repr(shortconv_mix_provider(7))
        self.assertIn("shortconv0.in_proj[4103]", state)
        self.assertIn("shortconv0.in_proj[2055]", mixed)
        self.assertIn("shortconv0.prev2[7]", mixed)
        self.assertIn("shortconv0.prev1[7]", mixed)
        self.assertIn("shortconv0.conv_weight.values[21]", mixed)
        self.assertIn("shortconv0.conv_weight.values[22]", mixed)
        self.assertIn("shortconv0.conv_weight.values[23]", mixed)

    def test_shortconv_mix_runtime_is_chunked(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = PackPaths(Path(directory))
            configure_bos_embedding_runtime(paths)
            configure_shortconv0_mix_runtime(paths)
            block = (paths.functions / "runtime" / "shortconv0_mix" / "block_0.mcfunction").read_text()
        self.assertEqual(block.count(" append compute "), 512)
        self.assertNotIn("lfm:scratch scalar", block)

    def test_ffn_gate_runtime_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = PackPaths(Path(directory))
            configure_bos_embedding_runtime(paths)
            configure_quant_matvec_runtime(
                paths, "ffn_gate0", "Q2_K", "ffn_input0", "ffn0.gate", 2048, 8192, "done"
            )
            row = (paths.functions / "runtime" / "ffn_gate0" / "row.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "ffn_gate0" / "load.mcfunction").read_text()
            loader_count = len(list((paths.functions / "runtime" / "ffn_gate0" / "load").glob("*.mcfunction")))
        self.assertEqual(row.count("row_acc set compute"), 1)
        self.assertIn("load_selected with storage lfm:job", loader)
        self.assertEqual(loader_count, 32)

    def test_ffn_down_runtime_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = PackPaths(Path(directory))
            configure_bos_embedding_runtime(paths)
            configure_quant_matvec_runtime(
                paths, "ffn_down0", "Q3_K", "ffn0.activated", "ffn0.down", 8192, 2048, "done"
            )
            row = (paths.functions / "runtime" / "ffn_down0" / "row.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "ffn_down0" / "load.mcfunction").read_text()
            loader_count = len(list((paths.functions / "runtime" / "ffn_down0" / "load").glob("*.mcfunction")))
        self.assertEqual(row.count("row_acc set compute"), 1)
        self.assertIn("load_selected with storage lfm:job", loader)
        self.assertEqual(loader_count, 32)
        self.assertNotIn("increment_chunk_row", row)
        self.assertIn("unless data storage lfm:scratch matrix.rows[-1]", row)

    def test_swiglu_provider_uses_pow_and_both_inputs(self):
        provider = repr(swiglu_provider(7))
        self.assertIn("minecraft:pow", provider)
        self.assertIn("ffn0.gate[7]", provider)
        self.assertIn("ffn0.up[7]", provider)

    def test_layer1_runtime_reuses_layer0_float_providers(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            float_before = len(list(paths.float_providers.rglob("*.json")))
            configure_shortconv_layer_runtime(paths, 1)
            float_after = len(list(paths.float_providers.rglob("*.json")))
            row = (paths.functions / "runtime" / "layer1_shortconv_in" / "row.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "layer1_shortconv_in" / "load" / "0.mcfunction").read_text()
            final = (paths.functions / "runtime" / "layer1_ffn_residual" / "block_7.mcfunction").read_text()
            mix_load = (paths.functions / "runtime" / "layer1_shortconv_mix" / "load.mcfunction").read_text()
            mix_final = (paths.functions / "runtime" / "layer1_shortconv_mix" / "block_7.mcfunction").read_text()
        self.assertEqual(float_before, float_after)
        self.assertIn("lfm:shortconv0_in/row", row)
        self.assertIn('source:"layers/001/shortconv_in/000"', loader)
        self.assertIn("lfm_w_layers_001_shortconv_in_0:p0", loader)
        self.assertIn('phase set value "layer1_done"', final)
        self.assertIn("lfm:cache shortconv.layer1.prev1", mix_load)
        self.assertIn("lfm:cache shortconv.layer1.prev2", mix_final)

    def test_layer2_cached_attention_projects_q_and_uses_gqa_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            float_before = len(list(paths.float_providers.rglob("*.json")))
            configure_attention_layer_runtime(paths, 2)
            float_after = len(list(paths.float_providers.rglob("*.json")))
            v_row = (paths.functions / "runtime" / "layer2_attn_v" / "row.mcfunction").read_text()
            k_row = (paths.functions / "runtime" / "layer2_attn_k" / "row.mcfunction").read_text()
            q_row = (paths.functions / "runtime" / "layer2_attn_q" / "row.mcfunction").read_text()
            out_row = (paths.functions / "runtime" / "layer2_attn_out" / "row.mcfunction").read_text()
            cache_load = (paths.functions / "runtime" / "layer2_attn_context" / "load.mcfunction").read_text()
            key_select = (paths.functions / "runtime" / "layer2_attn_context" / "select_key_04.mcfunction").read_text()
            score_done = (paths.functions / "runtime" / "layer2_attn_context" / "score_done_check.mcfunction").read_text()
            head0 = (paths.functions / "runtime" / "layer2_attn_k_norm" / "head_00.mcfunction").read_text()
            q_rope = (paths.functions / "runtime" / "layer2_attn_q_rope" / "head_31.mcfunction").read_text()
            for phase in ("prepare_head", "score", "exp", "weighted"):
                classifier = (paths.functions / "runtime/classify" / f"layer2_attn_context_{phase}.mcfunction").read_text()
                self.assertIn("batchable set value 1b", classifier)
                self.assertIn("batch_steps set value 31", classifier)
            self.assertEqual((paths.functions / "runtime/dispatch_fast/layer2_attn_out_load.mcfunction").read_text(), "return 0\n")
        self.assertEqual(float_after - float_before, 201)
        self.assertIn("lfm:attention_v/row", v_row)
        self.assertIn("lfm:attention_k/row", k_row)
        self.assertIn("lfm:attention_k/row", q_row)
        self.assertIn("lfm:attention_out/row", out_row)
        self.assertIn("lfm:cache attention.layer2.keys append", cache_load)
        self.assertIn("keys[$(pos)][64]", key_select)
        self.assertIn("$(context_length)", score_done)
        self.assertEqual(head0.count("attention_head_norm/apply/"), 64)
        self.assertEqual(q_rope.count("attention_rope/"), 64)

    def test_lm_head_updates_argmax_without_storing_all_logits(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            float_before = len(list(paths.float_providers.rglob("*.json")))
            configure_lm_head_runtime(paths, rows=512)
            float_after = len(list(paths.float_providers.rglob("*.json")))
            row = (paths.functions / "runtime" / "lm_head" / "row.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "lm_head" / "load.mcfunction").read_text()
            done = (paths.functions / "runtime" / "lm_head" / "done.mcfunction").read_text()
            load = (paths.functions / "load.mcfunction").read_text()
        self.assertEqual(float_after - float_before, 1)
        self.assertNotIn("logits append", row)
        self.assertIn("row_acc 10000000", row)
        self.assertLess(row.index("result.token_id"), row.index("increment_row"))
        self.assertIn("#best lfm.argmax -2147483648", loader)
        self.assertIn('state set value "done"', done)
        self.assertIn("scoreboard objectives add lfm.argmax dummy", load)
        self.assertIn("runtime/generation/on_token", done)

    def test_generation_runtime_schedules_continuation_and_collects_output(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_generation_runtime(paths)
            on_token = (paths.functions / "runtime" / "generation" / "on_token.mcfunction").read_text()
            start = (paths.functions / "api" / "start_generate_bos.mcfunction").read_text()
            more = (paths.functions / "api" / "generate_more.mcfunction").read_text()
        self.assertIn("token_ids append", on_token)
        self.assertIn("pieces append", on_token)
        self.assertIn("schedule function lfm:runtime/generation/continue 1t replace", on_token)
        self.assertIn("result:{token_id:7}", on_token)
        self.assertIn("$(max_tokens)", start)
        self.assertIn("function lfm:api/continue", more)

    def test_prefill_runtime_skips_lm_head_until_the_prompt_queue_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_lm_head_runtime(paths, rows=512)
            configure_token_embedding_runtime(paths, vocab_size=512)
            configure_prefill_runtime(paths)
            complete = (paths.functions / "runtime" / "prefill" / "token_complete.mcfunction").read_text()
            next_token = (paths.functions / "runtime" / "prefill" / "next.mcfunction").read_text()
            api = (paths.functions / "api" / "start_prompt.mcfunction").read_text()
            append_api = (paths.functions / "api" / "append_prompt.mcfunction").read_text()
            dispatch = (paths.functions / "runtime" / "dispatch" / "prefill_token_complete.mcfunction").read_text()
        self.assertIn("queue[0] run return run function lfm:runtime/prefill/next", complete)
        self.assertIn('phase set value "final_norm_load"', complete)
        self.assertIn("cache position set compute", next_token)
        self.assertIn("cache tokens append", next_token)
        self.assertIn("token_embedding/start", next_token)
        self.assertIn("$(tokens)", api)
        self.assertIn("#prefill_length", api)
        self.assertIn("cache position", append_api)
        self.assertIn("function lfm:api/continue", append_api)
        self.assertIn("lfm:runtime/prefill/token_complete", dispatch)

    def test_prefix_cache_keys_include_history_and_save_only_one_kv_row(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, kernel_widths=(256,))
            paths = PackPaths(paths.root, "model_a")
            configure_bos_embedding_runtime(paths, model_sha=paths.model_sha)
            configure_prefill_runtime(paths, [2, 5])
            runtime = paths.functions / "runtime"
            start = (paths.functions / "api/start_bos.mcfunction").read_text()
            lookup = (runtime / "prefix/lookup.mcfunction").read_text()
            save = (runtime / "prefix/save.mcfunction").read_text()
            restore = (runtime / "prefix/restore.mcfunction").read_text()
            complete = (runtime / "prefill/token_complete.mcfunction").read_text()
        self.assertIn("v1_model_a", start)
        self.assertIn('key:"$(prefix)_$(input_token)"', lookup)
        self.assertIn("entries[4]", save)
        self.assertIn("lfm:cache shortconv set from storage lfm:prefix entry.shortconv", restore)
        for layer in (2, 5):
            for field in ("keys", "values"):
                path = f"attention.layer{layer}.{field}"
                self.assertIn(f"{path}[-1]", save)
                self.assertIn(f"{path} append", restore)
        self.assertLess(complete.index("prefill/next"), complete.index("prefix/complete"))

    def test_tokenizer_lookup_uses_dynamic_macro_index(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_tokenizer_runtime(paths)
            lookup = (paths.functions / "runtime" / "tokenizer" / "lookup.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "tokenizer" / "load.mcfunction").read_text()
            load = (paths.functions / "load.mcfunction").read_text()
        self.assertIn("unless data storage lfm:tokenizer {loaded:1b}", lookup)
        self.assertIn("tokens[$(token_id)]", lookup)
        self.assertIn("data.values", loader)
        self.assertIn("loaded set value 1b", loader)
        self.assertNotIn("function lfm:runtime/tokenizer/load", load)

    def test_large_lookup_tables_are_loaded_lazily(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_rope_table_runtime(paths)
            configure_minecraft_input_runtime(paths, [6], [7])
            load = (paths.functions / "load.mcfunction").read_text()
            rope_select = (paths.functions / "runtime" / "rope" / "select.mcfunction").read_text()
            chat = (paths.functions / "api" / "chat.mcfunction").read_text()
        self.assertNotIn("runtime/rope/load", load)
        self.assertNotIn("runtime/input/load", load)
        self.assertIn("unless data storage lfm:rope {loaded:1b}", rope_select)
        self.assertIn("unless data storage lfm:input_lookup {loaded:1b}", chat)

    def test_token_embedding_selects_shared_lm_head_row(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_kernel_pack(directory, clean=True, kernel_widths=(256,))
            configure_bos_embedding_runtime(paths)
            configure_token_embedding_runtime(paths)
            prepare = (paths.functions / "runtime" / "token_embedding" / "prepare.mcfunction").read_text()
            loader = (paths.functions / "runtime" / "token_embedding" / "load.mcfunction").read_text()
            selected = (paths.float_providers / "token_embedding/2047.json").read_text()
            step = (paths.functions / "runtime" / "token_embedding" / "step.mcfunction").read_text()
            api = (paths.functions / "api" / "start_token.mcfunction").read_text()
            continuation = (paths.functions / "api" / "continue.mcfunction").read_text()
            row_index = (paths.int_providers / "token_embedding" / "row_index.json").read_text()
            load_selected = (paths.functions / "runtime" / "token_embedding" / "load_selected.mcfunction").read_text()
            load255 = (paths.functions / "runtime" / "token_embedding" / "load" / "255.mcfunction").read_text()
        self.assertIn("token_embedding/chunk", prepare)
        self.assertIn("load_selected with storage lfm:job", loader)
        self.assertIn("load/$(chunk)", load_selected)
        self.assertIn("lm_head/255", load255)
        self.assertIn("lfm_w_lm_head_15:p255", load255)
        self.assertIn("embedding_row.q[2047]", selected)
        self.assertIn("embedding_row.s[127]", selected)
        self.assertIn("embedding_row.d[7]", selected)
        self.assertEqual(step.count("activation append compute"), 2048)
        self.assertIn("255", row_index)
        self.assertIn("$(token)", api)
        self.assertIn("result.token_id", continuation)
        self.assertIn("token_embedding/start", continuation)


if __name__ == "__main__":
    unittest.main()
