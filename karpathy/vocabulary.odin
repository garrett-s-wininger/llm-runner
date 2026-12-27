package karpathy;

import "core:mem";
import "core:os";
import "../llama2";

load_vocabulary :: proc(path: string, tokens: []llama2.Token, allocator: mem.Allocator) -> os.Error {
    handle := os.open(path, {.Read}) or_return;
    defer os.close(handle);

    max_token_length := u32(read_value(handle, u32le) or_return);
    for i in 0..<len(tokens) {
        merge_score := f32(read_value(handle, f32le) or_return);
        token_length := u32(read_value(handle, u32le) or_return);

        if token_length > max_token_length {
            return os.General_Error.Invalid_File;
        }

        token := llama2.Token{
            score = merge_score,
            text = make([]u8, token_length, allocator),
        };

        _, read_err := os.read_full(handle, token.text[:]);
        if read_err != nil {
            return read_err;
        }

        tokens[i] = token;
    }

    eof_test: [1]u8;
    _, eof_err := os.read_full(handle, eof_test[:]);
    if eof_err == nil {
        return os.General_Error.Invalid_File;
    } else {
        if eof_err != .EOF {
            return eof_err;
        }
    }

    return nil
}
