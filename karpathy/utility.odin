package karpathy;

import "base:intrinsics";
import "core:io";
import "core:os";
import "core:slice";

@(private="package")
read_value :: proc(handle: ^os.File, $T: typeid) -> (value: T, error: os.Error)
where intrinsics.type_is_integer(T) || intrinsics.type_is_float(T) {
	bytes: [size_of(T)]u8;
	_, read_err := os.read_full(handle, bytes[:]);
	if read_err == .EOF {
		return {}, io.Error.Unexpected_EOF;
	}
	if read_err != nil {
		return {}, read_err;
	}

	return slice.to_type(bytes[:], T), nil;
}

@(private="package")
read_f32_slice :: proc(handle: ^os.File, count: u64) -> (values: []f32, error: os.Error) {
	values = make([]f32, count);
	bytes := slice.reinterpret([]u8, values);
	_, read_err := os.read_full(handle, bytes);
	if read_err != nil {
		return {}, read_err;
	}

	return values, nil;
}
