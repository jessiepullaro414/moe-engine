# LLAMA = a llama.cpp source tree (for the lookup tables), BIN = the build whose kernels are the baseline
LLAMA ?= $(HOME)/src-master/m3
BIN   ?= $(LLAMA)/build/bin
B     := build
ASM   := $(wildcard kernels/*.S)
OBJ   := $(ASM:kernels/%.S=$(B)/%.o)
CFLAGS := -O2 -g -Wall -I$(B) -DBIN_DIR='"$(BIN)"'

all: $(B)/harness $(B)/libasmkernels.so $(B)/libreftiles.so

$(B)/gen: gen_tables.c
	@mkdir -p $(B)
	$(CC) -O1 -w -I$(LLAMA)/ggml/src -I$(LLAMA)/ggml/include $< -o $@
$(B)/tables.inc: $(B)/gen
	$(B)/gen > $@

# every "KERNEL type, variant" line of kernels/*.S becomes an entry
$(B)/registry.inc: $(ASM)
	@mkdir -p $(B)
	sed -nE 's/^KERNEL +([a-z0-9_]+), *([a-z0-9_]+).*/KERNEL(\1, \2)/p' $(ASM) > $@
$(B)/%.o: kernels/%.S $(wildcard kernels/*.inc) $(B)/tables.inc
	$(CC) -c -g -Ikernels -I$(B) $< -o $@
$(B)/harness: harness.c harness.h $(OBJ) $(B)/registry.inc
	$(CC) $(CFLAGS) harness.c $(OBJ) -o $@ -ldl -lm -lpthread
$(B)/libasmkernels.so: preload.c harness.h $(OBJ) $(B)/registry.inc
	$(CC) $(CFLAGS) -fPIC -fvisibility=hidden -shared preload.c $(OBJ) -o $@ -ldl

# llama.cpp's tile code, for the harness; what it doesn't use of libggml stays unresolved
$(B)/libreftiles.so: ref_tiles.cpp $(wildcard $(LLAMA)/ggml/src/ggml-cpu/tiled/*)
	@mkdir -p $(B)
	$(CXX) -std=gnu++17 -O3 -DNDEBUG -march=native -fPIC -shared -w -I$(LLAMA)/ggml/src/ggml-cpu -I$(LLAMA)/ggml/src -I$(LLAMA)/ggml/include $< -o $@

check: all
	$(B)/harness check
clean:
	rm -rf $(B)
.PHONY: all check clean
