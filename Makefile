CC      ?= gcc
CFLAGS  := -std=c11 -O2 -march=x86-64-v3 -mno-avx512vnni -Wall -Wextra -Werror -Iinclude
LDFLAGS := -lm

BUILD_DIR := build
PIN_VERIFY := $(BUILD_DIR)/pin_verify

.PHONY: all clean check-vnni test

all: $(PIN_VERIFY)

$(PIN_VERIFY): src/pin_verify.c include/keystone_pin.h include/nf8_cells.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ src/pin_verify.c $(LDFLAGS)

check-vnni: $(PIN_VERIFY)
	@if objdump -d $(PIN_VERIFY) | grep -iE '\bvpdp'; then \
		echo "HARD_BLOCK: VNNI instruction detected in $(PIN_VERIFY)" >&2; \
		exit 1; \
	fi
	@echo "VNNI_CHECK_OK binary=$(PIN_VERIFY) vpdp_ops=0"

test: $(PIN_VERIFY) check-vnni
	python3 test_nf4_to_int8.py
	python3 test_pin_load.py
	python3 test_fast_parity.py
	python3 test_universal_keystone_pin.py

clean:
	rm -rf $(BUILD_DIR)
