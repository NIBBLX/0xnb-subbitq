CXX         ?= g++
CXXFLAGS    := -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Iinclude
ASANFLAGS   := -std=c++20 -O1 -g -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Iinclude
SCALARFLAGS := -std=c++20 -O2 -mno-avx2 -pthread -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Iinclude

.PHONY: all test asan scalar python test-python bench clean

all: build/test_subbitq build/bench_vs_rabitq build/bench_pareto build/liboxnb_subbitq.so

build:
	mkdir -p build

build/test_subbitq: tests/test_subbitq.cpp include/oxnb/subbitq/*.hpp | build
	$(CXX) $(CXXFLAGS) tests/test_subbitq.cpp -o $@

build/test_subbitq_asan: tests/test_subbitq.cpp include/oxnb/subbitq/*.hpp | build
	$(CXX) $(ASANFLAGS) tests/test_subbitq.cpp -o $@

build/test_subbitq_scalar: tests/test_subbitq.cpp include/oxnb/subbitq/*.hpp | build
	$(CXX) $(SCALARFLAGS) tests/test_subbitq.cpp -o $@

build/bench_vs_rabitq: bench/bench_vs_rabitq.cpp include/oxnb/subbitq/*.hpp | build
	$(CXX) $(CXXFLAGS) bench/bench_vs_rabitq.cpp -o $@

build/bench_pareto: bench/bench_pareto.cpp include/oxnb/subbitq/*.hpp | build
	$(CXX) $(CXXFLAGS) bench/bench_pareto.cpp -o $@

build/liboxnb_subbitq.so: src/c_api.cpp include/oxnb/subbitq/*.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -shared src/c_api.cpp -o $@

test: build/test_subbitq
	./build/test_subbitq

asan: build/test_subbitq_asan
	./build/test_subbitq_asan

scalar: build/test_subbitq_scalar
	./build/test_subbitq_scalar

python: build/liboxnb_subbitq.so

test-python: build/liboxnb_subbitq.so
	python3 python/test_python_api.py

clean:
	rm -rf build
