CC := clang
CFLAGS := -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude
FRAMEWORKS := -framework Foundation -framework Metal
DYLIB_ARCHS := -arch arm64 -arch x86_64
SHADER_EMBED := build/reflex_shader_embed.h

.PHONY: all test bench clean

all: build/libmetal_reflex.dylib build/test_reflex_gpu

build:
	mkdir -p build

$(SHADER_EMBED): shaders/reflex_warp.metal | build
	{ \
	  echo '/* Auto-generated from shaders/reflex_warp.metal — do not edit */'; \
	  echo '#ifndef METAL_REFLEX_SHADER_EMBED_H'; \
	  echo '#define METAL_REFLEX_SHADER_EMBED_H'; \
	  xxd -i -n metal_reflex_warp_shader $< | \
	    sed -e 's/^unsigned char /static const unsigned char /' \
	        -e 's/^unsigned int /static const unsigned int /'; \
	  echo '#endif'; \
	} > $@

build/libmetal_reflex.dylib: src/metal_reflex.m include/metal_reflex.h shaders/reflex_warp.metal $(SHADER_EMBED) | build
	$(CC) $(CFLAGS) -Ibuild $(DYLIB_ARCHS) -dynamiclib src/metal_reflex.m $(FRAMEWORKS) -o $@

build/test_reflex_gpu: tests/test_reflex_gpu.m build/libmetal_reflex.dylib | build
	$(CC) $(CFLAGS) tests/test_reflex_gpu.m -Lbuild -lmetal_reflex -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test: build/test_reflex_gpu
	./build/test_reflex_gpu

build/reflex_bench: tools/reflex_bench.m build/libmetal_reflex.dylib | build
	$(CC) $(CFLAGS) tools/reflex_bench.m -Lbuild -lmetal_reflex -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

bench: build/reflex_bench
	./build/reflex_bench

clean:
	rm -rf build
