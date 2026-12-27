package llama2;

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
