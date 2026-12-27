package regression

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"

import "../../karpathy"
import "../../llama2"

@(test)
stories_15m_greedy_regression :: proc(t: ^testing.T) {
	expected_prompt := [3]u32{1, 9038, 29889};
	expected_predictions := [2]Greedy_Prediction{{739, 12.5224066, " It"}, {471, 16.5041866, " was"}};
	check_stories_greedy(t, "vendor/tinyllamas/stories15M.bin", "vendor/llama2/tokenizer.bin", expected_prompt[:], expected_predictions[:]);
}

@(test)
stories_260k_greedy_regression :: proc(t: ^testing.T) {
	expected_prompt := [3]u32{1, 403, 426};
	expected_predictions := [2]Greedy_Prediction{{321, 12.1318445, " On"}, {328, 12.1473770, " day"}};
	check_stories_greedy(
		t,
		"vendor/tinyllamas/stories260K/stories260K.bin",
		"vendor/tinyllamas/stories260K/tok512.bin",
		expected_prompt[:],
		expected_predictions[:],
	);
}

Greedy_Prediction :: struct {
	token_id: u32,
	logit: f32,
	text: string,
}

check_stories_greedy :: proc(
	t: ^testing.T,
	model_path, vocabulary_path: string,
	expected_prompt: []u32,
	expected_predictions: []Greedy_Prediction,
) {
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

	if !testing.expectf(t, slice.equal(prompt_ids[:], expected_prompt), "Expected prompt IDs %v, got %v", expected_prompt, prompt_ids) {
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
	byte_buffer: [1]u8;
	previous_token := prompt_ids[len(prompt_ids) - 1];
	for expected, step in expected_predictions {
		if step > 0 {
			logits = llama2.forward_pass(&model, previous_token, u32(len(prompt_ids) + step - 1), &inference);
		}

		token := llama2.select_next_token(logits, 0, {});
		if !testing.expect_value(t, token, expected.token_id) {
			return;
		}
		testing.expectf(t, math.abs(logits[token] - expected.logit) < 1e-4,
			"Expected prediction %d logit near %v, got %v", step + 1, expected.logit, logits[token]);

		piece := llama2.decode_token(previous_token, vocabulary[token], &byte_buffer);
		testing.expect_value(t, string(piece), expected.text);
		previous_token = token;
	}
}
