package main

import "core:fmt";
import "core:io";
import "core:os";
import "core:slice";

MODEL_PATH := "vendor/tinyllamas/stories15M.bin"

read_u32 :: proc(handle: ^os.File) -> (value: u32, error: os.Error) {
	size: [4]u8;
	read_count, read_err := os.read_full(handle, size[:]);
	if read_err != nil {
		if read_err == .EOF && read_count != len(size) {
			return 0, io.Error.Unexpected_EOF;
		}

		return 0, read_err;
	}

	return slice.to_type(size[:], u32), nil;
}

read_weights :: proc(handle: ^os.File, size: u64) -> (weights: []f32, error: os.Error) {
	values := make([]f32, size);
	bytes := slice.reinterpret([]u8, values);
	_, read_err := os.read_full(handle, bytes);
	if read_err != nil {
		return {}, read_err;
	}

	return values, nil;
}

K0_Model_Parameters :: struct {
	shape: u32,
	hidden_layer_dimension: u32,
	transformer_layers: u32,
	attention_heads: u32,
	key_value_heads: u32,
	vocabulary_size: i32,
	max_sequence_length: u32,
	embeddings: []f32,
	normalization_weights: []f32,
	query_projection_weights: []f32,
	key_projection_weights: []f32,
	value_projection_weights: []f32,
	attention_output_projection_weights: []f32,
	feed_forward_normalization_scales: []f32,
	feed_forward_gate_projection: []f32,
	feed_forward_down_projection: []f32,
	feed_forward_up_projection: []f32,
	final_normalization_weights: []f32,
	rotary_position_embedding_cosine: []f32,
	rotary_position_embedding_sine: []f32,
}

load_model :: proc(path: string) -> (params: K0_Model_Parameters, error: os.Error) {
	handle := os.open(path, {.Read}) or_return;
	defer os.close(handle);

	shape := read_u32(handle) or_return;
	hidden_layer := read_u32(handle) or_return;
	transformer_layers := read_u32(handle) or_return;
	attention_heads := read_u32(handle) or_return;
	key_value_heads := read_u32(handle) or_return;
	vocabulary_size := read_u32(handle) or_return;
	max_sequence_length := read_u32(handle) or_return;

	if attention_heads == 0 || shape % attention_heads != 0 {
		return {}, os.General_Error.Invalid_File;
	}

	head_size := shape / attention_heads;
	query_width := u64(attention_heads) * u64(head_size);
	key_value_width := u64(key_value_heads) * u64(head_size);

	embeddings := read_weights(handle, u64(vocabulary_size * shape)) or_return;
	normalization_weights := read_weights(
		handle,
		u64(transformer_layers * shape),
	) or_return;

	query_projection_weights := read_weights(
		handle,
		u64(transformer_layers) * query_width * u64(shape),
	) or_return;

	key_projection_weights := read_weights(
		handle,
		u64(transformer_layers) * key_value_width * u64(shape),
	) or_return;

	value_projection_weights := read_weights(
		handle,
		u64(transformer_layers) * key_value_width * u64(shape),
	) or_return;

	attention_output_projection_weights := read_weights(
		handle,
		u64(transformer_layers) * u64(shape) * query_width,
	) or_return;

	feed_forward_normalization_scales := read_weights(
		handle,
		u64(transformer_layers) * u64(shape),
	) or_return;

	feed_forward_projection_count := u64(transformer_layers) * u64(shape) * u64(hidden_layer);
	feed_forward_gate_projection := read_weights(
		handle,
		feed_forward_projection_count,
	) or_return;

	feed_forward_down_projection := read_weights(
		handle,
		feed_forward_projection_count,
	) or_return;

	feed_forward_up_projection := read_weights(
		handle,
		feed_forward_projection_count,
	) or_return;

	final_normalization_weights := read_weights(
		handle,
		u64(shape),
	) or_return;

	rotary_position_embedding_count := u64(max_sequence_length) * (u64(head_size) / 2);
	rotary_position_embedding_cosine := read_weights(
		handle,
		rotary_position_embedding_count,
	) or_return;

	rotary_position_embedding_sine := read_weights(
		handle,
		rotary_position_embedding_count,
	) or_return;

	return K0_Model_Parameters{
		shape = shape,
		hidden_layer_dimension = hidden_layer,
		transformer_layers = transformer_layers,
		attention_heads = attention_heads,
		key_value_heads = key_value_heads,
		vocabulary_size = transmute(i32)vocabulary_size,
		max_sequence_length = max_sequence_length,
		embeddings = embeddings,
		normalization_weights = normalization_weights,
		query_projection_weights = query_projection_weights,
		key_projection_weights = key_projection_weights,
		value_projection_weights = value_projection_weights,
		attention_output_projection_weights = attention_output_projection_weights,
		feed_forward_normalization_scales = feed_forward_normalization_scales,
		feed_forward_gate_projection = feed_forward_gate_projection,
		feed_forward_down_projection = feed_forward_down_projection,
		feed_forward_up_projection = feed_forward_up_projection,
		final_normalization_weights = final_normalization_weights,
		rotary_position_embedding_cosine = rotary_position_embedding_cosine,
		rotary_position_embedding_sine = rotary_position_embedding_sine,
	}, nil;
}

main :: proc() {
	model_parameters, load_err := load_model(MODEL_PATH);
	if load_err != nil {
		fmt.eprintln("Failed to load model", MODEL_PATH, "-", load_err);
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
}
