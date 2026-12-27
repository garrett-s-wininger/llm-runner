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

forward_pass :: proc(model: ^Model_Parameters, token_id: u32, position: u32, state: []f32) {
    assert(len(state) == int(model.shape));
    normalized_state := make([]f32, len(state));
    defer delete(normalized_state);

    copy_embeddings(token_id, model.embeddings, state);
    root_mean_squared_normalization(state, model.normalization_weights[:len(state)], normalized_state);

    query_output := make([]f32, len(state));
    defer delete(query_output);

    query_weight_count := len(query_output) * len(normalized_state);
    project(normalized_state, model.query_projection_weights[:query_weight_count], query_output);

    head_size := len(state) / int(model.attention_heads);
    key_value_width := int(model.key_value_heads) * head_size;
    key_output := make([]f32, key_value_width);
    defer delete(key_output);

    key_value_weight_count := key_value_width * len(normalized_state);
    project(normalized_state, model.key_projection_weights[:key_value_weight_count], key_output);

    value_output := make([]f32, key_value_width);
    defer delete(value_output);

    project(normalized_state, model.value_projection_weights[:key_value_weight_count], value_output);
    rotary_position_encode(
        query_output,
        position,
        head_size,
        model.rotary_position_embedding_cosine,
        model.rotary_position_embedding_sine
    );

    rotary_position_encode(
        key_output,
        position,
        head_size,
        model.rotary_position_embedding_cosine,
        model.rotary_position_embedding_sine
    );

    // TODO(garrett): Continue attention
    // TODO(garrett): Feed forward
    // TODO(garrett): Loop over remaining layers
    // TODO(garrett): Final predictions
}
