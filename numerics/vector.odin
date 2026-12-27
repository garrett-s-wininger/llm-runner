package numerics;

import "core:math";

dot_product :: proc(left, right: []f32) -> f32 {
    assert(len(left) == len(right));
    sum := f32(0);
    for value, i in left {
        sum += value * right[i];
    }

    return sum;
}

project :: proc(input, weights, output: []f32) {
    width := len(input);
    assert(len(weights) == len(output) * width);

    for row in 0..<len(output) {
        start := row * width;
        output[row] = dot_product(weights[start : start + width], input);
    }
}

root_mean_squared_normalization :: proc(input, scales, output: []f32, epsilon: f32) {
    assert(len(input) > 0 && len(input) == len(scales) && len(scales) == len(output));

    mean_square := dot_product(input, input) / f32(len(input));
    factor := 1 / math.sqrt(mean_square + epsilon);
    for value, i in input {
        output[i] = value * factor * scales[i];
    }
}

softmax :: proc(scores: []f32, temperature: f32 = 1) {
    assert(len(scores) > 0);
    assert(temperature > 0 && !math.is_inf(temperature));

    highest := scores[0];
    for score in scores[1:] {
        highest = max(highest, score);
    }

    total := f32(0);
    for score, i in scores {
        scores[i] = math.exp((score - highest) / temperature);
        total += scores[i];
    }

    for i in 0..<len(scores) {
        scores[i] /= total;
    }
}

sigmoid_linear_unit :: proc(x: f32) -> f32 {
    return x / (1 + math.exp(-x));
}
