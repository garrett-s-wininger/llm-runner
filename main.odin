package main

import "core:fmt";
import "core:os";

import "karpathy";

MODEL_PATH := "vendor/tinyllamas/stories15M.bin"
VOCABULARY_PATH := "vendor/llama2/tokenizer.bin"

main :: proc() {
	model_parameters, model_load_err := karpathy.load_checkpoint_v0(MODEL_PATH);
	if model_load_err != nil {
		fmt.eprintln("Failed to load model", MODEL_PATH, "-", model_load_err);
		os.exit(1);
	}

	// NOTE(garrett): Model Metadata
	fmt.println("Metadata");
	fmt.println("========\n");
	fmt.println("Model Width:", model_parameters.shape);
	fmt.println("Dimension Size:", model_parameters.hidden_layer_dimension);
	fmt.println("Transformer Layers:", model_parameters.transformer_layers);
	fmt.println("Attention Heads:", model_parameters.attention_heads);
	fmt.println("Key/Value Heads:", model_parameters.key_value_heads);
	fmt.println("Vocabulary Size:", model_parameters.vocabulary_size);
	fmt.println("Max Sequence Length:", model_parameters.max_sequence_length);

	// NOTE(garrett): Embeddings/Weights
	fmt.println("");
	fmt.println("Embeddings");
	fmt.println("==========\n");
	fmt.println("First Embedding:", model_parameters.embeddings[0]);
	fmt.println("First Normalization Weight:", model_parameters.normalization_weights[0]);
	fmt.println("First Query Projection Weight:", model_parameters.query_projection_weights[0]);
	fmt.println("First Key Projection Weight:", model_parameters.key_projection_weights[0]);
	fmt.println("First Value Projection Weight:", model_parameters.value_projection_weights[0]);
	fmt.println("First Attention Output Weight:", model_parameters.attention_output_projection_weights[0]);
	fmt.println("First Feed-Forward RMSNorm Scale:", model_parameters.feed_forward_normalization_scales[0]);
	fmt.println("First Feed-Forward Gate Projection:", model_parameters.feed_forward_gate_projection[0]);
	fmt.println("First Feed-Forward Down Projection:", model_parameters.feed_forward_down_projection[0]);
	fmt.println("First Feed-Forward Up Projection:", model_parameters.feed_forward_up_projection[0]);
	fmt.println("First Final-Normalization Weight:", model_parameters.final_normalization_weights[0]);
	fmt.println("First RoPE Embedding (Cosine) Entry:", model_parameters.rotary_position_embedding_cosine[0]);
	fmt.println("First RoPE Embedding (Sine) Entry:", model_parameters.rotary_position_embedding_sine[0]);

	// NOTE(garrett): We ignore cleanup of the dynamic allocation here and let the OS reclaim it on
	// program death. When it's appropriate to have more sophisticated management, we should keep
	// this in mind to avoid leaks.
	tokens := make([]karpathy.Token, int(model_parameters.vocabulary_size));
	vocab_load_err := karpathy.load_vocabulary(VOCABULARY_PATH, tokens)
	if vocab_load_err != nil {
		fmt.eprintln("\nFailed to load vocabulary", VOCABULARY_PATH, "-", vocab_load_err);
		os.exit(1);
	}

	// NOTE(garrett): Token Vocabulary
	fmt.println("");
	fmt.println("Vocabulary");
	fmt.println("==========\n");
	fmt.println("First Token:", string(tokens[0].text));
}
