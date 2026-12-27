package llama2;

import "core:encoding/hex";
import "core:math";
import "core:unicode/utf8";

BOS_TOKEN_ID :: u32(1);
EOS_TOKEN_ID :: u32(2);

@(private="file")
BYTE_TOKEN_START :: u32(3);

Token :: struct {
    score: f32,
    text: []u8,
}

@(private="file")
lookup :: proc(text: string, vocabulary: []Token) -> (index: u32, found: bool) {
    for i := 0; i < len(vocabulary); i += 1 {
        if string(vocabulary[i].text) == text {
            return u32(i), true;
        }
    }

    return 0, false;
}

@(private="file")
best_pair :: proc(token_ids: []u32, vocabulary: []Token) -> (replace_target: u32, token_id: u32, found: bool) {
    max_value := math.inf_f32(-1);
    replaces := u32(0);
    selected_token_id := u32(0);
    candidate_found := false;

    // NOTE(garrett): The beginning-of-sequence token at index 0 stays out of merges.
    for i in 1..<len(token_ids) - 1 {
        left := vocabulary[token_ids[i]].text;
        right := vocabulary[token_ids[i+1]].text;

        combined := make([]u8, len(left) + len(right));
        defer delete(combined);

        copy(combined[:len(left)], left);
        copy(combined[len(left):], right);

        candidate_id, found := lookup(string(combined), vocabulary[:]);
        if !found {
            continue;
        }

        candidate_found = true
        candidate_token := vocabulary[candidate_id];

        if candidate_token.score > max_value {
            max_value = candidate_token.score;
            selected_token_id = candidate_id;
            replaces = u32(i);
        }
    }

    return replaces, selected_token_id, candidate_found;
}

@(private="file")
merge :: proc(token_ids: ^[dynamic]u32, vocabulary: []Token) {
    for {
        merge_start, merge_candidate, merge_found := best_pair(token_ids[:], vocabulary);
        if !merge_found {
            break;
        }

        token_ids[merge_start] = merge_candidate;
        ordered_remove(token_ids, int(merge_start) + 1);
    }
}

decode_token :: proc(previous_token_id: u32, token: Token, byte_buffer: ^[1]u8) -> []u8 {
    text := token.text;
    if previous_token_id == BOS_TOKEN_ID && len(text) > 0 && text[0] == ' ' {
        text = text[1:];
    }

    if len(text) == 6 && string(text[:3]) == "<0x" && text[5] == '>' {
        decoded, ok := hex.decode_into_buffer(text[3:5], byte_buffer[:]);
        if ok {
            return decoded;
        }
    }

    return text;
}

// NOTE(garrett): The caller owns the returned token IDs. An unsupported prompt returns nil.
tokenize :: proc(text: string, vocabulary: []Token) -> [dynamic]u32 {
    ids := make([dynamic]u32, 0, len(text) + 2);
    append(&ids, BOS_TOKEN_ID);

    if text == "" {
        return ids;
    }

    leading_space, leading_space_found := lookup(" ", vocabulary[:]);
    if !leading_space_found {
        delete(ids);
        return nil;
    }

    append(&ids, leading_space);

    for offset := 0; offset < len(text); {
        _, width := utf8.decode_rune_in_string(text[offset:]);
        piece := text[offset : offset + width];
        offset += width;

        index, found := lookup(piece[:], vocabulary[:]);
        if !found {
            for i in 0..<len(piece) {
                byte_token_id := BYTE_TOKEN_START + u32(piece[i]);
                if int(byte_token_id) >= len(vocabulary) {
                    delete(ids);
                    return nil;
                }

                append(&ids, byte_token_id);
            }

            continue;
        }

        append(&ids, index);
    }

    merge(&ids, vocabulary);
    return ids;
}
