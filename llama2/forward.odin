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

forward_pass :: proc(model: ^Model_Parameters, token_id: u32, position: u32, state, key_cache, value_cache: []f32) -> []f32 {
    assert(len(state) == int(model.shape));
    assert(position < model.max_sequence_length);
    normalized_state := make([]f32, len(state));
    defer delete(normalized_state);

    copy_embeddings(token_id, model.embeddings, state);

    for layer in 0..<int(model.transformer_layers) {
        normalized_start := layer * len(state);
        root_mean_squared_normalization(
            state,
            model.normalization_weights[normalized_start : normalized_start + len(state)],
            normalized_state
        );

        query_output := make([]f32, len(state));
        defer delete(query_output);

        query_weight_count := len(query_output) * len(normalized_state);
        query_weight_start := layer * query_weight_count;
        project(
            normalized_state,
            model.query_projection_weights[query_weight_start : query_weight_start + query_weight_count],
            query_output
        );

        query_heads := int(model.attention_heads);
        key_value_heads := int(model.key_value_heads);
        assert(key_value_heads > 0 && query_heads % key_value_heads == 0);

        head_size := len(state) / query_heads;
        key_value_width := key_value_heads * head_size;
        key_output := make([]f32, key_value_width);
        defer delete(key_output);

        key_value_weight_count := key_value_width * len(normalized_state);
        key_value_start := layer * key_value_weight_count;
        project(
            normalized_state,
            model.key_projection_weights[key_value_start : key_value_start + key_value_weight_count],
            key_output
        );

        value_output := make([]f32, key_value_width);
        defer delete(value_output);

        project(
            normalized_state,
            model.value_projection_weights[key_value_start : key_value_start + key_value_weight_count],
            value_output,
        );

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

        cache_start := (layer * int(model.max_sequence_length) + int(position)) * key_value_width;
        cache_end := cache_start + key_value_width;
        copy(key_cache[cache_start : cache_end], key_output);
        copy(value_cache[cache_start : cache_end], value_output);

        attention_output := make([]f32, len(query_output));
        defer delete(attention_output);

        scores := make([]f32, int(position) + 1);
        defer delete(scores);

        layer_cache_start := layer * int(model.max_sequence_length) * key_value_width;
        queries_per_kv_head := query_heads / key_value_heads;

        for query_head in 0..<query_heads {
            query_start := query_head * head_size;
            query := query_output[query_start : query_start + head_size];
            kv_head_offset := (query_head / queries_per_kv_head) * head_size;

            for past in 0..<len(scores) {
                start := layer_cache_start + past * key_value_width + kv_head_offset;
                key := key_cache[start : start + head_size];
                scores[past] = attention_score(query, key);
            }

            softmax(scores);

            for component in 0..<head_size {
                sum := f32(0);
                for past in 0..<len(scores) {
                    start := layer_cache_start + past * key_value_width + kv_head_offset;
                    sum += scores[past] * value_cache[start + component];
                }

                attention_output[query_start + component] = sum;
            }
        }

        projected_attention := make([]f32, len(state));
        defer delete(projected_attention);

        projected_attention_size := len(projected_attention) * len(attention_output);
        projected_attention_start := layer * projected_attention_size;
        project(
            attention_output,
            model.attention_output_projection_weights[projected_attention_start : projected_attention_start + projected_attention_size],
            projected_attention
        );

        for i in 0..<len(projected_attention) {
            state[i] += projected_attention[i];
        }

        feed_forward_normalization_start := layer * len(state);
        root_mean_squared_normalization(
            state,
            model.feed_forward_normalization_scales[feed_forward_normalization_start : feed_forward_normalization_start + len(state)],
            normalized_state,
        );

        gate_output := make([]f32, int(model.hidden_layer_dimension));
        defer delete(gate_output);

        gate_weight_count := len(gate_output) * len(normalized_state);
        gate_start := layer * gate_weight_count;
        project(
            normalized_state,
            model.feed_forward_gate_projection[gate_start : gate_start + gate_weight_count],
            gate_output,
        );

        for x, i in gate_output {
            gate_output[i] = sigmoid_linear_unit(x);
        }

        up_output := make([]f32, int(model.hidden_layer_dimension));
        defer delete(up_output);

        project(
            normalized_state,
            model.feed_forward_up_projection[gate_start : gate_start + gate_weight_count],
            up_output,
        );

        assert(len(gate_output) == len(up_output));
        for i in 0..<len(gate_output) {
            gate_output[i] *= up_output[i];
        }

        down_output := make([]f32, len(state));
        defer delete(down_output);

        project(
            gate_output,
            model.feed_forward_down_projection[gate_start : gate_start + gate_weight_count],
            down_output,
        );

        for i in 0..<len(down_output) {
            state[i] += down_output[i];
        }
    }

    root_mean_squared_normalization(
        state,
        model.final_normalization_weights,
        normalized_state,
    );

    // NOTE(garrett): It is up to the caller to manage this memory.
    logits := make([]f32, model.vocabulary_size);
    project(
        normalized_state,
        model.embeddings,
        logits,
    );

    return logits;
}
