CC ?= gcc
CFLAGS ?= -O3 -shared -fPIC
PYTHON ?= python3

.PHONY: all build figures clean-fss nishimori clean

all: build figures

build: code/libmc_engine.so

code/libmc_engine.so: code/mc_engine.c
	$(CC) $(CFLAGS) $< -o $@ -lm

figures:
	$(PYTHON) code/make_figures.py

clean-fss: build
	$(PYTHON) code/exp1_clean_fss.py

nishimori: build
	$(PYTHON) code/exp1b_nishimori.py

clean:
	rm -f code/libmc_engine.so
