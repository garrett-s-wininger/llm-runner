package regression

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"

import "../../karpathy"
import "../../llama2"

@(test)
stories_15m_greedy_regression :: proc(t: ^testing.T) {
	model_path :: "vendor/tinyllamas/stories15M.bin";
	vocabulary_path :: "vendor/llama2/tokenizer.bin";

	data: mem.Dynamic_Arena;
	mem.dynamic_arena_init(&data);
	defer mem.dynamic_arena_destroy(&data);

	allocator := mem.dynamic_arena_allocator(&data);
	model, model_err := karpathy.load_checkpoint_v0(model_path, allocator);
	if !testing.expectf(t, model_err == nil, "Could not load %s (%v). See Submodule Setup in README.md.", model_path, model_err) {
		return;
	}

	vocabulary := make([]llama2.Token, int(model.vocabulary_size), allocator);
	vocabulary_err := karpathy.load_vocabulary(vocabulary_path, vocabulary, allocator);
	if !testing.expectf(t, vocabulary_err == nil, "Could not load %s (%v). See Submodule Setup in README.md.", vocabulary_path, vocabulary_err) {
		return;
	}

	prompt_ids := llama2.tokenize("Once.", vocabulary);
	defer delete(prompt_ids);

	expected_prompt := [3]u32{1, 9038, 29889};
	if !testing.expectf(t, slice.equal(prompt_ids[:], expected_prompt[:]), "Expected prompt IDs %v, got %v", expected_prompt, prompt_ids) {
		return;
	}

	inference := llama2.init_inference_state(&model, allocator);
	logits: []f32;
	for token_id, position in prompt_ids {
		logits = llama2.forward_pass(&model, token_id, u32(position), &inference);
	}

	if !testing.expect_value(t, len(logits), int(model.vocabulary_size)) {
		return;
	}

	// NOTE(garrett): Reference values from llama2.c. Check scores as well as IDs to catch cache errors.
	first := llama2.select_next_token(logits, 0, {});
	if !testing.expect_value(t, first, u32(739)) {
		return;
	}
	testing.expectf(t, math.abs(logits[first] - 12.5224066) < 1e-4, "Expected first prediction logit near 12.5224066, got %v", logits[first]);

	logits = llama2.forward_pass(&model, first, u32(len(prompt_ids)), &inference);
	second := llama2.select_next_token(logits, 0, {});
	if !testing.expect_value(t, second, u32(471)) {
		return;
	}
	testing.expectf(t, math.abs(logits[second] - 16.5041866) < 1e-4, "Expected second prediction logit near 16.5041866, got %v", logits[second]);

	byte_buffer: [1]u8;
	first_text := llama2.decode_token(prompt_ids[len(prompt_ids) - 1], vocabulary[first], &byte_buffer);
	testing.expect_value(t, string(first_text), " It");
	second_text := llama2.decode_token(first, vocabulary[second], &byte_buffer);
	testing.expect_value(t, string(second_text), " was");
}
