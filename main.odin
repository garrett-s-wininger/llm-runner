package main

import "core:fmt";
import "core:mem";
import "core:os";

import "karpathy";
import "llama2";

ENCODING_SEQUENCE := "Once.";
MODEL_PATH := "vendor/tinyllamas/stories15M.bin"
VOCABULARY_PATH := "vendor/llama2/tokenizer.bin"
END_OF_SEQUENCE_TOKEN_ID :: u32(2);
MAX_GENERATED_TOKENS :: 256;

main :: proc() {
	status := run();
	if status != 0 {
		os.exit(status);
	}
}

highest_scoring_token :: proc(logits: []f32) -> u32 {
	assert(len(logits) > 0);
	best := 0;
	for logit, index in logits {
		if logit > logits[best] {
			best = index;
		}
	}

	return u32(best);
}

run :: proc() -> int {
	data: mem.Dynamic_Arena;
	mem.dynamic_arena_init(&data);
	defer mem.dynamic_arena_destroy(&data);
	data_allocator := mem.dynamic_arena_allocator(&data);

	model_parameters, model_load_err := karpathy.load_checkpoint_v0(MODEL_PATH, data_allocator);
	if model_load_err != nil {
		fmt.eprintln("Failed to load model", MODEL_PATH, "-", model_load_err);
		return 1;
	}

	tokens := make([]llama2.Token, int(model_parameters.vocabulary_size), data_allocator);
	vocab_load_err := karpathy.load_vocabulary(VOCABULARY_PATH, tokens, data_allocator);
	if vocab_load_err != nil {
		fmt.eprintln("\nFailed to load vocabulary", VOCABULARY_PATH, "-", vocab_load_err);
		return 1;
	}

	token_ids := llama2.tokenize(ENCODING_SEQUENCE, tokens);
	defer delete(token_ids);

	fmt.println("Inference");
	fmt.println("=========\n");
	fmt.println("Prompt:", ENCODING_SEQUENCE, "\n");

	inference := llama2.init_inference_state(&model_parameters, data_allocator);
	generate(&model_parameters, &inference, token_ids[:], tokens);
	fmt.println();

	return 0;
}

generate :: proc(
	model: ^llama2.Model_Parameters,
	inference: ^llama2.Inference_State,
	prompt_ids: []u32,
	vocabulary: []llama2.Token,
) {
	previous_token_id: u32;
	next_token_id := END_OF_SEQUENCE_TOKEN_ID;
	for token_id, position in prompt_ids {
		logits := llama2.forward_pass(model, token_id, u32(position), inference);
		if position == len(prompt_ids) - 1 {
			previous_token_id = token_id;
			next_token_id = highest_scoring_token(logits);
		}
	}

	byte_buffer: [1]u8;
	position_limit := min(len(prompt_ids) + MAX_GENERATED_TOKENS, int(model.max_sequence_length));
	for position := len(prompt_ids); position < position_limit; position += 1 {
		if next_token_id == END_OF_SEQUENCE_TOKEN_ID {
			break;
		}

		piece := llama2.decode_token(previous_token_id, vocabulary[next_token_id], &byte_buffer);
		fmt.print(string(piece));

		logits := llama2.forward_pass(model, next_token_id, u32(position), inference);
		previous_token_id = next_token_id;
		next_token_id = highest_scoring_token(logits);
	}
}
