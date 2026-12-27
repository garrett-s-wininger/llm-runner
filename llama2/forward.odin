package llama2;

import "core:math";

@(private="file")
EPSILON :: f32(1e-5);

@(private="file")
copy_embeddings :: proc(token_id: u32, embeddings: []f32, destination: []f32) {
    start := int(token_id) * len(destination);
    copy(destination[:], embeddings[start:start+len(destination)]);
}

@(private="file")
root_mean_squared_normalization :: proc(state, scales, destination: []f32) {
    assert(len(state) == len(scales))
    assert(len(scales) == len(destination))

    sum := f32(0);
    for i in 0..<len(state) {
        sum += (state[i] * state[i]);
    }

    mean_square := sum / f32(len(state));
    factor := 1 / math.sqrt(mean_square + EPSILON);
    for i in 0..<len(state) {
        destination[i] = state[i] * factor * scales[i];
    }
}

@(private="file")
project :: proc(input, weights, output: []f32) {
    width := len(input);
    assert(len(weights) == len(output) * width);

    for row in 0..<len(output) {
        start := row * width;
        row_weights := weights[start : start + width];

        sum := f32(0);
        for weight, i in row_weights {
            sum += weight * input[i];
        }

        output[row] = sum;
    }
}

@(private="file")
rotary_position_encode :: proc(vector: []f32, position: u32, head_size: int, cosines, sines: []f32) {
    pairs_per_head := head_size / 2;
    table_start := int(position) * pairs_per_head;

    for head_start := 0; head_start < len(vector); head_start += head_size {
        for pair in 0..<pairs_per_head {
            i := head_start + 2 * pair;
            c := cosines[table_start + pair];
            s := sines[table_start + pair];

            x, y := vector[i], vector[i + 1];
            vector[i]     = x * c - y * s;
            vector[i + 1] = x * s + y * c;
        }
    }
}

@(private="file")
attention_score :: proc(query_head, key_head: []f32) -> f32 {
    assert(len(query_head) == len(key_head));

    sum := f32(0);
    for i in 0..<len(query_head) {
        sum += (query_head[i] * key_head[i]);
    }

    return sum / math.sqrt(f32(len(query_head)));
}

@(private="file")
softmax :: proc(scores: []f32) {
    assert(len(scores) > 0);

    highest := scores[0];
    for score in scores[1:] {
        highest = max(highest, score);
    }

    total := f32(0);
    for score, i in scores {
        scores[i] = math.exp(score - highest);
        total += scores[i];
    }

    for i in 0..<len(scores) {
        scores[i] /= total;
    }
}

@(private="file")
sigmoid_linear_unit :: proc(x: f32) -> f32 {
    return x / (1 + math.exp(-x));
}

@(private="file")
layer_weights :: proc(weights: []f32, layer, count: int) -> []f32 {
    start := layer * count;
    return weights[start : start + count];
}

@(private="file")
apply_attention :: proc(model: ^Model_Parameters, inference: ^Inference_State, layer: int, position: u32) {
    state := inference.token_state;
    normalized := inference.normalized_state;
    width := len(state);
    head_size := inference.head_size;
    key_value_width := inference.key_value_width;

    root_mean_squared_normalization(state, layer_weights(model.normalization_weights, layer, width), normalized);

    layer_cache_start := layer * int(model.max_sequence_length) * key_value_width;
    cache_start := layer_cache_start + int(position) * key_value_width;
    cache_end := cache_start + key_value_width;
    key := inference.key_cache[cache_start : cache_end];
    value := inference.value_cache[cache_start : cache_end];

    query_weight_count := len(inference.query) * width;
    key_value_weight_count := key_value_width * width;
    project(normalized, layer_weights(model.query_projection_weights, layer, query_weight_count), inference.query);
    project(normalized, layer_weights(model.key_projection_weights, layer, key_value_weight_count), key);
    project(normalized, layer_weights(model.value_projection_weights, layer, key_value_weight_count), value);

    cosines := model.rotary_position_embedding_cosine;
    sines := model.rotary_position_embedding_sine;
    rotary_position_encode(inference.query, position, head_size, cosines, sines);
    rotary_position_encode(key, position, head_size, cosines, sines);

    scores := inference.attention_scores[:int(position) + 1];
    for query_head in 0..<int(model.attention_heads) {
        query_start := query_head * head_size;
        query := inference.query[query_start : query_start + head_size];
        key_value_head_offset := (query_head / inference.queries_per_key_value_head) * head_size;

        for past in 0..<len(scores) {
            start := layer_cache_start + past * key_value_width + key_value_head_offset;
            cached_key := inference.key_cache[start : start + head_size];
            scores[past] = attention_score(query, cached_key);
        }

        softmax(scores);

        for component in 0..<head_size {
            sum := f32(0);
            for past in 0..<len(scores) {
                start := layer_cache_start + past * key_value_width + key_value_head_offset;
                sum += scores[past] * inference.value_cache[start + component];
            }

            inference.attention_output[query_start + component] = sum;
        }
    }

    output_weight_count := len(inference.attention_output) * width;
    project(
        inference.attention_output,
        layer_weights(model.attention_output_projection_weights, layer, output_weight_count),
        inference.projected_output,
    );

    for i in 0..<width {
        state[i] += inference.projected_output[i];
    }
}

@(private="file")
apply_feed_forward :: proc(model: ^Model_Parameters, inference: ^Inference_State, layer: int) {
    state := inference.token_state;
    normalized := inference.normalized_state;
    width := len(state);
    gate := inference.gate_output;
    up := inference.up_output;

    root_mean_squared_normalization(
        state,
        layer_weights(model.feed_forward_normalization_scales, layer, width),
        normalized,
    );

    projection_weight_count := len(gate) * width;
    project(normalized, layer_weights(model.feed_forward_gate_projection, layer, projection_weight_count), gate);
    project(normalized, layer_weights(model.feed_forward_up_projection, layer, projection_weight_count), up);
    for x, i in gate {
        gate[i] = sigmoid_linear_unit(x) * up[i];
    }

    project(gate, layer_weights(model.feed_forward_down_projection, layer, projection_weight_count), inference.projected_output);
    for i in 0..<width {
        state[i] += inference.projected_output[i];
    }
}

forward_pass :: proc(model: ^Model_Parameters, token_id: u32, position: u32, inference: ^Inference_State) -> []f32 {
    assert(position < model.max_sequence_length);
    copy_embeddings(token_id, model.embeddings, inference.token_state);

    for layer in 0..<int(model.transformer_layers) {
        apply_attention(model, inference, layer, position);
        apply_feed_forward(model, inference, layer);
    }

    root_mean_squared_normalization(
        inference.token_state,
        model.final_normalization_weights,
        inference.normalized_state,
    );

    project(inference.normalized_state, model.embeddings, inference.logits);
    return inference.logits;
}
