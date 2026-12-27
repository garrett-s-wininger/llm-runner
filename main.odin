package main

import "core:fmt";
import "core:math";
import "core:math/rand";
import "core:mem";
import "core:os";
import "core:strconv";

import "karpathy";
import "llama2";

DEFAULT_GENERATION_LIMIT :: 256;
DEFAULT_PROMPT :: "One sunny morning, Lily found a tiny bird with a hurt wing.";
DEFAULT_TEMPERATURE :: f32(0.5);
DEFAULT_MODEL_PATH :: "vendor/tinyllamas/stories15M.bin"
DEFAULT_TOKENIZER_PATH :: "vendor/llama2/tokenizer.bin"

Generation_Options :: struct {
	model_path: string,
	tokenizer_path: string,
	prompt: string,
	limit: int,
	temperature: f32,
	seed: Maybe(u64),
}

main :: proc() {
	options := Generation_Options{
		model_path = DEFAULT_MODEL_PATH,
		tokenizer_path = DEFAULT_TOKENIZER_PATH,
		prompt = DEFAULT_PROMPT,
		limit = DEFAULT_GENERATION_LIMIT,
		temperature = DEFAULT_TEMPERATURE,
	};

	for i := 1; i < len(os.args); i += 2 {
		option := os.args[i];
		if option == "-h" || option == "--help" {
			fmt.println("Usage: llm-runner [-m MODEL] [-z TOKENIZER] [-p PROMPT] [-l LIMIT] [-t TEMPERATURE] [-s SEED]");
			fmt.printf("  -m MODEL   Checkpoint path (default %q).\n", DEFAULT_MODEL_PATH);
			fmt.printf("  -z TOK     Matching tokenizer path (default %q).\n", DEFAULT_TOKENIZER_PATH);
			fmt.printf("  -p PROMPT  Prompt text (default %q).\n", DEFAULT_PROMPT);
			fmt.printf("  -l LIMIT   Maximum new tokens (default %d).\n", DEFAULT_GENERATION_LIMIT);
			fmt.printf("  -t TEMP    Sampling temperature (default %v, 0 for greedy).\n", DEFAULT_TEMPERATURE);
			fmt.println("  -s SEED    Unsigned 64-bit seed (default uses system entropy).");
			return;
		}

		if option != "-m" && option != "-z" && option != "-p" && option != "-l" && option != "-t" && option != "-s" {
			fmt.eprintf("Unknown option %q. Use --help for usage.\n", option);
			os.exit(1);
		}

		if i + 1 >= len(os.args) {
			fmt.eprintf("Expected a value for %s.\n", option);
			os.exit(1);
		}

		value := os.args[i + 1];
		switch option {
		case "-m":
			options.model_path = value;
		case "-z":
			options.tokenizer_path = value;
		case "-p":
			options.prompt = value;
		case "-l":
			limit, valid := parse_unsigned_integer(value);
			if !valid || limit > u64(max(int)) {
				fmt.eprintf("The token limit (-l) must be a non-negative integer, got %q.\n", value);
				os.exit(1);
			}

			options.limit = int(limit);
		case "-t":
			temperature, valid := strconv.parse_f32(value);
			if !valid || temperature < 0 || math.is_nan(temperature) || math.is_inf(temperature) {
				fmt.eprintf("The temperature (-t) must be finite and non-negative, got %q.\n", value);
				os.exit(1);
			}

			options.temperature = temperature;
		case "-s":
			seed, valid := parse_unsigned_integer(value);
			if !valid {
				fmt.eprintf("The seed (-s) must be an unsigned 64-bit integer, got %q.\n", value);
				os.exit(1);
			}

			options.seed = seed;
		}
	}

	status := run(options);
	if status != 0 {
		os.exit(status);
	}
}

parse_unsigned_integer :: proc(text: string) -> (u64, bool) {
	if len(text) == 0 {
		return 0, false;
	}

	value := u64(0);
	for i in 0..<len(text) {
		ch := text[i];
		if ch < '0' || ch > '9' {
			return 0, false;
		}

		digit := u64(ch - '0');
		if value > (max(u64) - digit) / 10 {
			return 0, false;
		}

		value = value * 10 + digit;
	}

	return value, true;
}

run :: proc(options: Generation_Options) -> int {
	data: mem.Dynamic_Arena;
	mem.dynamic_arena_init(&data);
	defer mem.dynamic_arena_destroy(&data);

	data_allocator := mem.dynamic_arena_allocator(&data);
	model_parameters, model_load_err := karpathy.load_checkpoint_v0(options.model_path, data_allocator);
	if model_load_err != nil {
		fmt.eprintln("Failed to load model", options.model_path, "-", model_load_err);
		return 1;
	}

	tokens := make([]llama2.Token, int(model_parameters.vocabulary_size), data_allocator);
	vocab_load_err := karpathy.load_vocabulary(options.tokenizer_path, tokens, data_allocator);
	if vocab_load_err != nil {
		fmt.eprintln("\nFailed to load vocabulary", options.tokenizer_path, "-", vocab_load_err);
		return 1;
	}

	token_ids := llama2.tokenize(options.prompt, tokens);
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

	fmt.println("Prompt:", options.prompt, "\n");
	fmt.print(options.prompt);

	rng_state: rand.Default_Random_State;
	rng := rand.default_random_generator();
	if seed, supplied := options.seed.?; supplied {
		rng_state = rand.create(seed);
		rng = rand.default_random_generator(&rng_state);
	}

	inference := llama2.init_inference_state(&model_parameters, data_allocator);
	generate(&model_parameters, &inference, token_ids[:], tokens, options.limit, rng, options.temperature);
	fmt.println();

	return 0;
}

generate :: proc(
	model: ^llama2.Model_Parameters,
	inference: ^llama2.Inference_State,
	prompt_ids: []u32,
	vocabulary: []llama2.Token,
	generation_limit: int,
	rng: rand.Generator,
	temperature: f32,
) {
	previous_token_id: u32;
	next_token_id := llama2.EOS_TOKEN_ID;
	for token_id, position in prompt_ids {
		logits := llama2.forward_pass(model, token_id, u32(position), inference);
		if position == len(prompt_ids) - 1 {
			previous_token_id = token_id;
			next_token_id = llama2.select_next_token(logits, temperature, rng);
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
		next_token_id = llama2.select_next_token(logits, temperature, rng);
	}
}
