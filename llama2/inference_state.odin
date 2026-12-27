package llama2;

import "core:mem";

Inference_State :: struct {
    head_size:                 int,
    key_value_width:           int,
    queries_per_key_value_head: int,
    token_state:               []f32,
    normalized_state:          []f32,
    query:                     []f32,
    attention_output:          []f32,
    projected_output:          []f32,
    gate_output:               []f32,
    up_output:                 []f32,
    attention_scores:          []f32,
    key_cache:                 []f32,
    value_cache:               []f32,
    logits:                    []f32,
}

init_inference_state :: proc(model: ^Model_Parameters, allocator: mem.Allocator) -> Inference_State {
    width := int(model.shape);
    hidden_width := int(model.hidden_layer_dimension);
    query_heads := int(model.attention_heads);
    key_value_heads := int(model.key_value_heads);

    assert(width > 0 && query_heads > 0 && width % query_heads == 0);
    assert(key_value_heads > 0 && query_heads % key_value_heads == 0);

    head_size := width / query_heads;
    key_value_width := key_value_heads * head_size;
    positions := int(model.max_sequence_length);
    cache_size := int(model.transformer_layers) * positions * key_value_width;

    return Inference_State{
        head_size                  = head_size,
        key_value_width            = key_value_width,
        queries_per_key_value_head = query_heads / key_value_heads,
        token_state                = make([]f32, width, allocator),
        normalized_state           = make([]f32, width, allocator),
        query                      = make([]f32, width, allocator),
        attention_output           = make([]f32, width, allocator),
        projected_output           = make([]f32, width, allocator),
        gate_output                = make([]f32, hidden_width, allocator),
        up_output                  = make([]f32, hidden_width, allocator),
        attention_scores           = make([]f32, positions, allocator),
        key_cache                  = make([]f32, cache_size, allocator),
        value_cache                = make([]f32, cache_size, allocator),
        logits                     = make([]f32, int(model.vocabulary_size), allocator),
    };
}
