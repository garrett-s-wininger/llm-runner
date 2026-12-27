package main

import "core:fmt";
import "core:mem";
import "core:os";

import "karpathy";
import "llama2";

MODEL_PATH :: "vendor/tinyllamas/stories15M.bin"
VOCABULARY_PATH :: "vendor/llama2/tokenizer.bin"
DEFAULT_PROMPT :: "One sunny morning, Lily found a tiny bird with a hurt wing.";
DEFAULT_GENERATION_LIMIT :: 256;

main :: proc() {
	prompt := DEFAULT_PROMPT;
	generation_limit := DEFAULT_GENERATION_LIMIT;
	for i := 1; i < len(os.args); i += 2 {
		option := os.args[i];
		if option == "-h" || option == "--help" {
			fmt.println("Usage: llm-runner [-p PROMPT] [-l LIMIT]");
			fmt.printf("  -p PROMPT  Prompt text (default %q).\n", DEFAULT_PROMPT);
			fmt.printf("  -l LIMIT   Maximum new tokens (default %d).\n", DEFAULT_GENERATION_LIMIT);
			return;
		}

		if option != "-p" && option != "-l" {
			fmt.eprintf("Unknown option %q. Use --help for usage.\n", option);
			os.exit(1);
		}

		if i + 1 >= len(os.args) {
			fmt.eprintf("Expected a value for %s.\n", option);
			os.exit(1);
		}

		value := os.args[i + 1];
		if option == "-p" {
			prompt = value;
		} else {
			limit, valid := parse_generation_limit(value);
			if !valid {
				fmt.eprintf("The token limit (-l) must be a non-negative integer, got %q.\n", value);
				os.exit(1);
			}

			generation_limit = limit;
		}
	}

	status := run(prompt, generation_limit);
	if status != 0 {
		os.exit(status);
	}
}

parse_generation_limit :: proc(text: string) -> (int, bool) {
	if len(text) == 0 {
		return 0, false;
	}

	limit := 0;
	for i in 0..<len(text) {
		digit := int(text[i]) - int('0');
		if digit < 0 || digit > 9 || limit > (max(int) - digit) / 10 {
			return 0, false;
		}

		limit = limit * 10 + digit;
	}

	return limit, true;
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

run :: proc(prompt: string, generation_limit: int) -> int {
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

	token_ids := llama2.tokenize(prompt, tokens);
	if token_ids == nil {
		fmt.eprintln("Could not encode the prompt with this tokenizer.");
		return 1;
	}
	defer delete(token_ids);

	if len(token_ids) > int(model_parameters.max_sequence_length) {
		fmt.eprintf("Prompt uses %d tokens, but the model only has %d positions.\n",
			len(token_ids), model_parameters.max_sequence_length);
		return 1;
	}

	fmt.println("Prompt:", prompt, "\n");
	fmt.print(prompt);

	inference := llama2.init_inference_state(&model_parameters, data_allocator);
	generate(&model_parameters, &inference, token_ids[:], tokens, generation_limit);
	fmt.println();

	return 0;
}

generate :: proc(
	model: ^llama2.Model_Parameters,
	inference: ^llama2.Inference_State,
	prompt_ids: []u32,
	vocabulary: []llama2.Token,
	generation_limit: int,
) {
	previous_token_id: u32;
	next_token_id := llama2.EOS_TOKEN_ID;
	for token_id, position in prompt_ids {
		logits := llama2.forward_pass(model, token_id, u32(position), inference);
		if position == len(prompt_ids) - 1 {
			previous_token_id = token_id;
			next_token_id = highest_scoring_token(logits);
		}
	}

	byte_buffer: [1]u8;
	remaining_positions := int(model.max_sequence_length) - len(prompt_ids);
	position_limit := len(prompt_ids) + min(generation_limit, remaining_positions);
	for position := len(prompt_ids); position < position_limit; position += 1 {
		if next_token_id == llama2.BOS_TOKEN_ID || next_token_id == llama2.EOS_TOKEN_ID {
			break;
		}

		piece := llama2.decode_token(previous_token_id, vocabulary[next_token_id], &byte_buffer);
		fmt.print(string(piece));

		logits := llama2.forward_pass(model, next_token_id, u32(position), inference);
		previous_token_id = next_token_id;
		next_token_id = highest_scoring_token(logits);
	}
}
