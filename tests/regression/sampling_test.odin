package regression

import "core:math"
import "core:testing"

import "../../llama2"
import "../../numerics"

@(test)
temperature_changes_sampling_weights :: proc(t: ^testing.T) {
	baseline := [2]f32{1, 0};
	cooler := baseline;
	numerics.softmax(baseline[:]);
	numerics.softmax(cooler[:], 0.5);

	testing.expectf(t, math.abs(baseline[0] - 0.7310586) < 1e-6, "Expected temperature 1 weight near 0.7310586, got %v", baseline[0]);
	testing.expectf(t, math.abs(cooler[0] - 0.8807971) < 1e-6, "Expected temperature 0.5 weight near 0.8807971, got %v", cooler[0]);
	testing.expect_value(t, llama2.sample_from_probabilities(baseline[:], 0.8), u32(1));
	testing.expect_value(t, llama2.sample_from_probabilities(cooler[:], 0.8), u32(0));
}

@(test)
sampling_uses_probability_boundaries :: proc(t: ^testing.T) {
	probabilities := [3]f32{0, 0.25, 0.75};
	testing.expect_value(t, llama2.sample_from_probabilities(probabilities[:], 0), u32(1));
	testing.expect_value(t, llama2.sample_from_probabilities(probabilities[:], 0.125), u32(1));
	testing.expect_value(t, llama2.sample_from_probabilities(probabilities[:], 0.25), u32(2));
	testing.expect_value(t, llama2.sample_from_probabilities(probabilities[:], 0.75), u32(2));

	rounded := [3]f32{0.25, 0.7499999, 0};
	testing.expect_value(t, llama2.sample_from_probabilities(rounded[:], 0.99999994), u32(1));
}
