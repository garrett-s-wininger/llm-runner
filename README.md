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

Once output, `bin/llm-runner` should be all you need to invoke in order to
test the runner.