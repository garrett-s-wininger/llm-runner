.PHONY: all clean test

all: bin/llm-runner

test: | bin
	odin test tests/regression -out:bin/llm-runner-test

clean:
	rm -rf bin

bin:
	mkdir -p $@

bin/llm-runner: main.odin $(wildcard karpathy/*.odin llama2/*.odin numerics/*.odin) | bin
	odin build . -out:$@
