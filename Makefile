CXX ?= c++
PYTHON ?= python3
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
.PHONY: test smoke
udsta/features.so: udsta/features.cpp
	$(CXX) -std=c++17 -O3 -ffp-contract=off -fPIC -shared $< -o $@
test: udsta/features.so
	$(PYTHON) -m unittest discover -s tests -v
smoke: test
	$(PYTHON) -m udsta smoke
