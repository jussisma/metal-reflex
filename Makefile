CC := clang
CFLAGS := -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude
FRAMEWORKS := -framework Foundation -framework Metal

.PHONY: all test clean

all: build/libmetal_reflex.dylib build/test_reflex_gpu

build:
	mkdir -p build

build/libmetal_reflex.dylib: src/metal_reflex.m include/metal_reflex.h shaders/reflex_warp.metal | build
	$(CC) $(CFLAGS) -dynamiclib src/metal_reflex.m $(FRAMEWORKS) -o $@

build/test_reflex_gpu: tests/test_reflex_gpu.m build/libmetal_reflex.dylib | build
	$(CC) $(CFLAGS) tests/test_reflex_gpu.m -Lbuild -lmetal_reflex -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test: build/test_reflex_gpu
	./build/test_reflex_gpu

clean:
	rm -rf build
