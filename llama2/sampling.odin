package llama2;

import "core:math/rand";
import "../numerics";

highest_scoring_token :: proc(logits: []f32) -> u32 {
    assert(len(logits) > 0);
    best := 0;
    for logit, index in logits {
        if logit > logits[best] {
            best = index;
        }
    }

    return u32(best);
}

sample_from_probabilities :: proc(probabilities: []f32, draw: f32) -> u32 {
    sum := f32(0);
    last_positive := -1;

    for probability, i in probabilities {
        sum += probability;
        if draw < sum {
            return u32(i);
        }

        if probability > 0 {
            last_positive = i;
        }
    }

    assert(last_positive >= 0);
    return u32(last_positive);
}

select_next_token :: proc(logits: []f32, temperature: f32, rng: rand.Generator) -> u32 {
    if temperature == f32(0) {
        return highest_scoring_token(logits);
    }

    numerics.softmax(logits, temperature);
    return sample_from_probabilities(logits, rand.float32(rng));
}
