package karpathy

Model_Parameters :: struct {
	shape: u32,
	hidden_layer_dimension: u32,
	transformer_layers: u32,
	attention_heads: u32,
	key_value_heads: u32,
	vocabulary_size: u32,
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
