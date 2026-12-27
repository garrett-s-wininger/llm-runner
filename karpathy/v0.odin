package karpathy

import "core:mem";
import "core:os";
import "../llama2";

load_checkpoint_v0 :: proc(path: string, allocator: mem.Allocator) -> (params: llama2.Model_Parameters, error: os.Error) {
	handle := os.open(path, {.Read}) or_return;
	defer os.close(handle);
	context.allocator = allocator;

	shape := u32(read_value(handle, u32le) or_return);
	hidden_layer := u32(read_value(handle, u32le) or_return);
	transformer_layers := u32(read_value(handle, u32le) or_return);
	attention_heads := u32(read_value(handle, u32le) or_return);
	key_value_heads := u32(read_value(handle, u32le) or_return);
	vocabulary_field := i32(read_value(handle, i32le) or_return);
	max_sequence_length := u32(read_value(handle, u32le) or_return);

	if attention_heads == 0 || shape % attention_heads != 0 {
		return {}, os.General_Error.Invalid_File;
	}

	// NOTE(garrett): A negative v0 vocabulary field means a separate output classifier.
	if vocabulary_field <= 0 {
		return {}, os.General_Error.Invalid_File;
	}

	head_size := shape / attention_heads;
	query_width := u64(attention_heads) * u64(head_size);
	key_value_width := u64(key_value_heads) * u64(head_size);

	embeddings := read_f32_slice(handle, u64(vocabulary_field) * u64(shape)) or_return;
	normalization_weights := read_f32_slice(
		handle,
		u64(transformer_layers * shape),
	) or_return;

	query_projection_weights := read_f32_slice(
		handle,
		u64(transformer_layers) * query_width * u64(shape),
	) or_return;

	key_projection_weights := read_f32_slice(
		handle,
		u64(transformer_layers) * key_value_width * u64(shape),
	) or_return;

	value_projection_weights := read_f32_slice(
		handle,
		u64(transformer_layers) * key_value_width * u64(shape),
	) or_return;

	attention_output_projection_weights := read_f32_slice(
		handle,
		u64(transformer_layers) * u64(shape) * query_width,
	) or_return;

	feed_forward_normalization_scales := read_f32_slice(
		handle,
		u64(transformer_layers) * u64(shape),
	) or_return;

	feed_forward_projection_count := u64(transformer_layers) * u64(shape) * u64(hidden_layer);
	feed_forward_gate_projection := read_f32_slice(
		handle,
		feed_forward_projection_count,
	) or_return;

	feed_forward_down_projection := read_f32_slice(
		handle,
		feed_forward_projection_count,
	) or_return;

	feed_forward_up_projection := read_f32_slice(
		handle,
		feed_forward_projection_count,
	) or_return;

	final_normalization_weights := read_f32_slice(
		handle,
		u64(shape),
	) or_return;

	rotary_position_embedding_count := u64(max_sequence_length) * (u64(head_size) / 2);
	rotary_position_embedding_cosine := read_f32_slice(
		handle,
		rotary_position_embedding_count,
	) or_return;

	rotary_position_embedding_sine := read_f32_slice(
		handle,
		rotary_position_embedding_count,
	) or_return;

	return llama2.Model_Parameters{
		shape = shape,
		hidden_layer_dimension = hidden_layer,
		transformer_layers = transformer_layers,
		attention_heads = attention_heads,
		key_value_heads = key_value_heads,
		vocabulary_size = u32(vocabulary_field),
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
