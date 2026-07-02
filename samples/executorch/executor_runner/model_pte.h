#pragma once
#include <stdint.h>

extern __attribute__((section("network_model_sec"), aligned(16))) unsigned char model_pte[];
extern unsigned int model_pte_len;
extern unsigned int model_pte_size;
