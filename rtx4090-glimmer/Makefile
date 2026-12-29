# make LLAMA=/path/to/llama.cpp
#
# llama.cpp must already be built. Its folder has to stay in place, because the server loads libraries from it.

ifndef LLAMA
$(error set LLAMA to a built llama.cpp folder: make LLAMA=/path/to/llama.cpp)
endif

CXX  := g++-13
NVCC := nvcc -O3 -std=c++17 -arch=sm_89 -ccbin $(CXX) -diag-suppress 550

CXXFLAGS := -std=c++17 -O2 -Wall -Wno-misleading-indentation -Wno-unused-function
INCLUDES := -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/common \
            -I$(LLAMA)/vendor -I$(LLAMA)/vendor/cpp-httplib

# must match the flags llama.cpp builds cpp-httplib with
HTTPLIB := -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576 \
           -DCPPHTTPLIB_LISTEN_BACKLOG=512 \
           -DCPPHTTPLIB_OPENSSL_SUPPORT \
           -DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768 \
           -DCPPHTTPLIB_TCP_NODELAY=1

LIBS := -Lbuild/lib -lllama-common -lllama -lggml -lggml-base -lssl -lcrypto -lpthread
RPATH := -Xlinker -rpath -Xlinker '$$ORIGIN/lib' -Xlinker -rpath-link -Xlinker build/lib

all: build/rtx4090-glimmer

build/rtx4090-glimmer: build/server.o build/engine.o
	$(NVCC) $^ $(LLAMA)/build/vendor/cpp-httplib/libcpp-httplib.a -o $@ $(LIBS) $(RPATH)

build/engine.o: src/engine.cu $(wildcard src/*.cuh) src/engine.h src/gguf.h | build/lib/.ok
	$(NVCC) -c $< -o $@

build/server.o: src/server.cpp src/cache.h src/engine.h | build/lib/.ok
	$(CXX) $(CXXFLAGS) $(HTTPLIB) $(INCLUDES) -c $< -o $@

build/lib/.ok:
	mkdir -p build/lib
	cp -a $(LLAMA)/build/bin/libllama.so* $(LLAMA)/build/bin/libllama-common.so* build/lib/
	cp -a $(LLAMA)/build/bin/libggml*.so* build/lib/
	touch $@

clean:
	rm -rf build

.PHONY: all clean
