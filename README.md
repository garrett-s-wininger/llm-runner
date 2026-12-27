# llm-runner

This repository is meant to explore how LLM's work and implement a runner for
local models. Unless stated otherwise, all code in this repository should be
considered to be in an experimental state.

## Requirements

- Git
- Odin
- Make

## Submodule Setup

We currently use a hardcoded model file for testing. Until we have more
flexibility and can drop the submodules, developers will want to run the
following to ensure that required files are present:

```bash
git submodule update --init --recursive
git -C vendor/tinyllamas lfs pull --include stories15M.bin
```

## Build

In order to produce the runner, the only command needed is the following:

```bash
make
```

Should you need to remove the generated outputs, the following will suffice:

```bash
make clean
```

## Run

Run `bin/llm-runner` to generate up to 256 new tokens. The default prompt is
`One sunny morning, Lily found a tiny bird with a hurt wing.` Use `-p` to
supply a prompt and `-l` to set a different generation limit.

```bash
bin/llm-runner -p "Once upon a time" -l 32
```

Use `-t` to set the sampling temperature (default `0.5`). Set `-t 0` for
greedy decoding. Use `-s` with an unsigned 64-bit integer to replay a sampled
run. Without a seed, Odin initializes the generator from system entropy.

```bash
bin/llm-runner -p "Once upon a time" -l 32 -t 0.8 -s 42
```

## Test

After completing the submodule setup, run `make test` from the repository root.
The suite in `tests/regression` checks the Stories 15M prompt `Once.` and its
first two greedy predictions against the expected token IDs and scores from
`llama2.c`. Sampling tests cover temperature scaling and probability
boundaries with fixed RNG rolls.
