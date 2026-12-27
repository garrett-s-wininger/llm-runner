package regression

import "core:mem"
import "core:slice"
import "core:testing"

import "../../karpathy"
import "../../llama2"

@(test)
stories_15m_utf8_tokenization :: proc(t: ^testing.T) {
	vocabulary_path :: "vendor/llama2/tokenizer.bin";
	data: mem.Dynamic_Arena;
	mem.dynamic_arena_init(&data);
	defer mem.dynamic_arena_destroy(&data);

	allocator := mem.dynamic_arena_allocator(&data);
	vocabulary := make([]llama2.Token, 32000, allocator);
	load_err := karpathy.load_vocabulary(vocabulary_path, vocabulary, allocator);
	if !testing.expectf(t, load_err == nil, "Could not load %s (%v). See Submodule Setup in README.md.", vocabulary_path, load_err) {
		return;
	}

	accent_ids := llama2.tokenize("é", vocabulary);
	defer delete(accent_ids);

	expected_accent := [2]u32{1, 904};
	testing.expectf(t, slice.equal(accent_ids[:], expected_accent[:]), "Expected é to encode as %v, got %v", expected_accent, accent_ids);

	emoji_ids := llama2.tokenize("🙂", vocabulary);
	defer delete(emoji_ids);

	expected_emoji := [6]u32{1, 29871, 243, 162, 156, 133};
	if !testing.expectf(t, slice.equal(emoji_ids[:], expected_emoji[:]), "Expected 🙂 to encode as %v, got %v", expected_emoji, emoji_ids) {
		return;
	}

	decoded := make([dynamic]u8, 0, len("🙂"));
	defer delete(decoded);

	byte_buffer: [1]u8;
	previous := emoji_ids[0];
	for token_id in emoji_ids[1:] {
		piece := llama2.decode_token(previous, vocabulary[token_id], &byte_buffer);
		append(&decoded, ..piece);
		previous = token_id;
	}
	testing.expect_value(t, string(decoded[:]), "🙂");
}
