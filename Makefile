.PHONY: all clean

all: bin/llm-runner

clean:
	rm -rf bin

bin:
	mkdir -p $@

bin/llm-runner: main.odin | bin
	odin build . -out:$@
