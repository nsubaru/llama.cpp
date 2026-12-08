#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-training.h"
#include "../src/llama-adapter.h"
#include "../src/llama-model.h"
#include "../src/llama-ext.h"
#include <chrono>
#include "ggml-cpu.h"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../ggml/src/ggml-impl.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

constexpr int offset_has_kv      = 1000;
constexpr int offset_has_tensors = 2000;
constexpr int offset_has_data    = 3000;

enum handcrafted_file_type {
    HANDCRAFTED_HEADER_BAD_MAGIC           =  10,
    HANDCRAFTED_HEADER_BAD_VERSION_0       =  15,
    HANDCRAFTED_HEADER_BAD_VERSION_1       =  20,
    HANDCRAFTED_HEADER_BAD_VERSION_FUTURE  =  30,
    HANDCRAFTED_HEADER_BAD_N_TENSORS       =  40,
    HANDCRAFTED_HEADER_BAD_N_KV            =  50,
    HANDCRAFTED_HEADER_EMPTY               = 800,

    HANDCRAFTED_KV_BAD_KEY_SIZE            =  10 + offset_has_kv,
    HANDCRAFTED_KV_EMPTY_KEY               =  15 + offset_has_kv,
    HANDCRAFTED_KV_BAD_TYPE                =  20 + offset_has_kv,
    // HANDCRAFTED_KV_BAD_VALUE_SIZE          =  30 + offset_has_kv, // removed because it can result in allocations > 1 TB (default sanitizer limit)
    HANDCRAFTED_KV_DUPLICATE_KEY           =  40 + offset_has_kv,
    HANDCRAFTED_KV_NUL_KEY                 =  45 + offset_has_kv,
    HANDCRAFTED_KV_BAD_ALIGN               =  50 + offset_has_kv,
    HANDCRAFTED_KV_WRONG_TYPE_ALIGN        =  55 + offset_has_kv,
    HANDCRAFTED_KV_SUCCESS                 = 800 + offset_has_kv,

    HANDCRAFTED_TENSORS_BAD_NAME_SIZE      =  10 + offset_has_tensors,
    HANDCRAFTED_TENSORS_BAD_N_DIMS         =  20 + offset_has_tensors,
    HANDCRAFTED_TENSORS_BAD_SHAPE          =  30 + offset_has_tensors,
    HANDCRAFTED_TENSORS_ZERO_DIM           =  35 + offset_has_tensors,
    HANDCRAFTED_TENSORS_NE_TOO_BIG         =  40 + offset_has_tensors,
    HANDCRAFTED_TENSORS_NBYTES_TOO_BIG     =  45 + offset_has_tensors,
    HANDCRAFTED_TENSORS_NBYTES_PAD_WRAP    =  46 + offset_has_tensors,
    HANDCRAFTED_TENSORS_BAD_TYPE           =  50 + offset_has_tensors,
    HANDCRAFTED_TENSORS_BAD_OFFSET         =  60 + offset_has_tensors,
    HANDCRAFTED_TENSORS_DUPLICATE_NAME     =  70 + offset_has_tensors,
    HANDCRAFTED_TENSORS_NUL_NAME           =  72 + offset_has_tensors,
    HANDCRAFTED_TENSORS_BAD_ALIGN          =  75 + offset_has_tensors,
    HANDCRAFTED_TENSORS_INCONSISTENT_ALIGN =  80 + offset_has_tensors,
    HANDCRAFTED_TENSORS_SUCCESS            = 800 + offset_has_tensors,
    HANDCRAFTED_TENSORS_CUSTOM_ALIGN       = 810 + offset_has_tensors,

    HANDCRAFTED_DATA_NOT_ENOUGH_DATA       =  10 + offset_has_data,
    HANDCRAFTED_DATA_BAD_ALIGN             =  15 + offset_has_data,
    HANDCRAFTED_DATA_INCONSISTENT_ALIGN    =  20 + offset_has_data,
    HANDCRAFTED_DATA_MEM_SIZE_OVERFLOW     =  30 + offset_has_data,
    HANDCRAFTED_DATA_SUCCESS               = 800 + offset_has_data,
    HANDCRAFTED_DATA_CUSTOM_ALIGN          = 810 + offset_has_data,
};

static std::string handcrafted_file_type_name(const enum handcrafted_file_type hft) {
    switch (hft) {
        case HANDCRAFTED_HEADER_BAD_MAGIC:           return "HEADER_BAD_MAGIC";
        case HANDCRAFTED_HEADER_BAD_VERSION_0:       return "HEADER_BAD_VERSION_0";
        case HANDCRAFTED_HEADER_BAD_VERSION_1:       return "HEADER_BAD_VERSION_1";
        case HANDCRAFTED_HEADER_BAD_VERSION_FUTURE:  return "HEADER_BAD_VERSION_FUTURE";
        case HANDCRAFTED_HEADER_BAD_N_KV:            return "HEADER_BAD_N_KV";
        case HANDCRAFTED_HEADER_BAD_N_TENSORS:       return "HEADER_BAD_N_TENSORS";
        case HANDCRAFTED_HEADER_EMPTY:               return "HEADER_EMPTY";

        case HANDCRAFTED_KV_BAD_KEY_SIZE:            return "KV_BAD_KEY_SIZE";
        case HANDCRAFTED_KV_EMPTY_KEY:               return "KV_EMPTY_KEY";
        case HANDCRAFTED_KV_BAD_TYPE:                return "KV_BAD_TYPE";
        case HANDCRAFTED_KV_DUPLICATE_KEY:           return "KV_DUPLICATE_KEY";
        case HANDCRAFTED_KV_NUL_KEY:                 return "KV_NUL_KEY";
        case HANDCRAFTED_KV_BAD_ALIGN:               return "KV_BAD_ALIGN";
        case HANDCRAFTED_KV_WRONG_TYPE_ALIGN:        return "KV_WRONG_TYPE_ALIGN";
        case HANDCRAFTED_KV_SUCCESS:                 return "KV_RANDOM_KV";

        case HANDCRAFTED_TENSORS_BAD_NAME_SIZE:      return "TENSORS_BAD_NAME_SIZE";
        case HANDCRAFTED_TENSORS_BAD_N_DIMS:         return "TENSORS_BAD_N_DIMS";
        case HANDCRAFTED_TENSORS_BAD_SHAPE:          return "TENSORS_BAD_SHAPE";
        case HANDCRAFTED_TENSORS_ZERO_DIM:           return "TENSORS_ZERO_DIM";
        case HANDCRAFTED_TENSORS_NE_TOO_BIG:         return "TENSORS_NE_TOO_BIG";
        case HANDCRAFTED_TENSORS_NBYTES_TOO_BIG:     return "TENSORS_NBYTES_TOO_BIG";
        case HANDCRAFTED_TENSORS_NBYTES_PAD_WRAP:    return "TENSORS_NBYTES_PAD_WRAP";
        case HANDCRAFTED_TENSORS_BAD_TYPE:           return "TENSORS_BAD_TYPE";
        case HANDCRAFTED_TENSORS_BAD_OFFSET:         return "TENSORS_BAD_OFFSET";
        case HANDCRAFTED_TENSORS_DUPLICATE_NAME:     return "TENSORS_DUPLICATE_NAME";
        case HANDCRAFTED_TENSORS_NUL_NAME:           return "TENSORS_NUL_NAME";
        case HANDCRAFTED_TENSORS_BAD_ALIGN:          return "TENSORS_BAD_ALIGN";
        case HANDCRAFTED_TENSORS_INCONSISTENT_ALIGN: return "TENSORS_INCONSISTENT_ALIGN";
        case HANDCRAFTED_TENSORS_SUCCESS:            return "TENSORS_SUCCESS";
        case HANDCRAFTED_TENSORS_CUSTOM_ALIGN:       return "TENSORS_CUSTOM_ALIGN";

        case HANDCRAFTED_DATA_NOT_ENOUGH_DATA:       return "DATA_NOT_ENOUGH_DATA";
        case HANDCRAFTED_DATA_BAD_ALIGN:             return "DATA_BAD_ALIGN";
        case HANDCRAFTED_DATA_INCONSISTENT_ALIGN:    return "DATA_INCONSISTENT_ALIGN";
        case HANDCRAFTED_DATA_MEM_SIZE_OVERFLOW:     return "DATA_MEM_SIZE_OVERFLOW";
        case HANDCRAFTED_DATA_SUCCESS:               return "DATA_SUCCESS";
        case HANDCRAFTED_DATA_CUSTOM_ALIGN:          return "DATA_CUSTOM_ALIGN";
    }
    GGML_ABORT("fatal error");
}

static bool expect_context_not_null(const enum handcrafted_file_type hft) {
    if (hft == HANDCRAFTED_TENSORS_ZERO_DIM) {
        return true;
    }
    if (hft < offset_has_kv) {
        return hft >= HANDCRAFTED_HEADER_EMPTY;
    }
    if (hft < offset_has_tensors) {
        return hft >= HANDCRAFTED_KV_SUCCESS;
    }
    if (hft < offset_has_data) {
        return hft >= HANDCRAFTED_TENSORS_SUCCESS;
    }
    return hft >= HANDCRAFTED_DATA_SUCCESS;
}

typedef std::pair<enum ggml_type, std::array<int64_t, GGML_MAX_DIMS>> tensor_config_t;

static std::vector<tensor_config_t> get_tensor_configs(std::mt19937 & rng) {
    std::vector<tensor_config_t> tensor_configs;
    tensor_configs.reserve(100);

    for (int i = 0; i < 100; ++i) {
        const enum ggml_type type = ggml_type(rng() % GGML_TYPE_COUNT);
        if (ggml_type_size(type) == 0) {
            continue;
        }

        std::array<int64_t, GGML_MAX_DIMS> shape = {1, 1, 1, 1};
        shape[0] = (1 + rng() % 10) * ggml_blck_size(type);
        const int n_dims = 1 + rng() % GGML_MAX_DIMS;
        for (int i = 1; i < n_dims; ++i) {
            shape[i] = 1 + rng() % 10;
        }

        tensor_configs.push_back(std::make_pair(type, shape));
    }

    return tensor_configs;
}

static std::vector<std::pair<enum gguf_type, enum gguf_type>> get_kv_types(std::mt19937 rng) {
    std::vector<std::pair<enum gguf_type, enum gguf_type>> kv_types;
    kv_types.reserve(100);

    for (int i = 0; i < 100; ++i) {
        const gguf_type type = gguf_type(rng() % GGUF_TYPE_COUNT);

        if (type == GGUF_TYPE_ARRAY) {
            const gguf_type type_arr = gguf_type(rng() % GGUF_TYPE_COUNT);
            if (type_arr == GGUF_TYPE_ARRAY) {
                continue;
            }
            kv_types.push_back(std::make_pair(type, type_arr));
            continue;
        }

        kv_types.push_back(std::make_pair(type, gguf_type(-1)));
    }
    std::shuffle(kv_types.begin(), kv_types.end(), rng);

    return kv_types;
}

template <typename T>
static void helper_write(FILE * file, const T & val) {
    GGML_ASSERT(fwrite(&val, 1, sizeof(val), file) == sizeof(val));
}

static void helper_write(FILE * file, const void * data, const size_t nbytes) {
    GGML_ASSERT(fwrite(data, 1, nbytes, file) == nbytes);
}

static std::vector<uint8_t> read_file_to_buffer(FILE * file) {
    GGML_ASSERT(file != nullptr);
    GGML_ASSERT(fseek(file, 0, SEEK_END) == 0);

    const long size = ftell(file);
    GGML_ASSERT(size >= 0);

    rewind(file);

    std::vector<uint8_t> data(static_cast<size_t>(size));
    GGML_ASSERT(fread(data.data(), 1, data.size(), file) == data.size());

    rewind(file);
    return data;
}

struct callback_reader_data {
    const uint8_t * data;
    size_t size;
};

static size_t read_buffer_callback(void * userdata, void * output, uint64_t offset, size_t len) {
    GGML_ASSERT(len > 0);

    const callback_reader_data & reader = *static_cast<callback_reader_data *>(userdata);

    if (offset > reader.size || len > reader.size - offset) {
        return 0;
    }

    const size_t data_offset = static_cast<size_t>(offset);
    const size_t nread = std::min(len, reader.size - data_offset);
    memcpy(static_cast<uint8_t *>(output), reader.data + data_offset, nread);
    return nread;
}

static FILE * get_handcrafted_file(const unsigned int seed, const enum handcrafted_file_type hft, const int extra_bytes = 0) {
    FILE * file = tmpfile();

    if (!file) {
        return file;
    }

    std::mt19937 rng(seed);
    uint32_t alignment = GGUF_DEFAULT_ALIGNMENT;

    if (hft == HANDCRAFTED_HEADER_BAD_MAGIC) {
        const char bad_magic[4] = {'F', 'U', 'G', 'G'};
        helper_write(file, bad_magic, sizeof(bad_magic));
    } else {
        helper_write(file, GGUF_MAGIC, 4);
    }

    if (hft == HANDCRAFTED_HEADER_BAD_VERSION_0) {
        const uint32_t version = 0;
        helper_write(file, version);
    } else if (hft == HANDCRAFTED_HEADER_BAD_VERSION_1) {
        const uint32_t version = 1;
        helper_write(file, version);
    } else if (hft == HANDCRAFTED_HEADER_BAD_VERSION_FUTURE) {
        const uint32_t version = GGUF_VERSION + 1;
        helper_write(file, version);
    } else {
        const uint32_t version = GGUF_VERSION;
        helper_write(file, version);
    }

    std::vector<tensor_config_t> tensor_configs;
    if (hft >= offset_has_tensors) {
        tensor_configs = get_tensor_configs(rng);
    }

    if (hft == HANDCRAFTED_DATA_MEM_SIZE_OVERFLOW) {
        tensor_configs.resize(2);

        tensor_configs[0] = { GGML_TYPE_I8, { 0x7FFFFFFFFFFFFFC0, 1, 1, 1 } };
        tensor_configs[1] = { GGML_TYPE_I8, { 0x7FFFFFFFFFFFFFC0, 1, 1, 1 } };
    }

    if (hft == HANDCRAFTED_TENSORS_NBYTES_PAD_WRAP) {
        tensor_configs.resize(1);
        // F32 with ne = [4, 2^30-1, 2^30+1, 1] so ggml_nbytes = 2^64 - 16.
        // this hits the GGML_PAD wrap window: pad wraps to 0.
        tensor_configs[0] = { GGML_TYPE_F32, { 4, INT64_C(1073741823), INT64_C(1073741825), 1 } };
    }

    if (hft == HANDCRAFTED_HEADER_BAD_N_TENSORS) {
        const uint64_t n_tensors = -1;
        helper_write(file, n_tensors);
    } else {
        const uint64_t n_tensors = tensor_configs.size();
        helper_write(file, n_tensors);
    }

    std::vector<std::pair<enum gguf_type, enum gguf_type>> kv_types;
    if (hft >= offset_has_kv) {
        kv_types = get_kv_types(rng);
    }
    {
        uint64_t n_kv = kv_types.size();
        if (hft == HANDCRAFTED_KV_BAD_ALIGN        || hft == HANDCRAFTED_KV_WRONG_TYPE_ALIGN ||
            hft == HANDCRAFTED_TENSORS_BAD_ALIGN   || hft == HANDCRAFTED_TENSORS_CUSTOM_ALIGN ||
            hft == HANDCRAFTED_DATA_BAD_ALIGN      || hft == HANDCRAFTED_DATA_CUSTOM_ALIGN) {

            n_kv += 1;
        } else if (hft == HANDCRAFTED_HEADER_BAD_N_KV) {
            n_kv = -1;
        }
        helper_write(file, n_kv);
    }

    if (hft < offset_has_kv) {
        while (ftell(file) % alignment != 0) {
            const char pad = 0;
            helper_write(file, pad);
        }

        for (int i = 0; i < extra_bytes; ++i) {
            const char tmp = 0;
            helper_write(file, tmp);
        }
        rewind(file);
        return file;
    }

    for (int i = 0; i < int(kv_types.size()); ++i) {
        const enum gguf_type type     = gguf_type(hft == HANDCRAFTED_KV_BAD_TYPE ? GGUF_TYPE_COUNT : kv_types[i].first);
        const enum gguf_type type_arr = gguf_type(hft == HANDCRAFTED_KV_BAD_TYPE ? GGUF_TYPE_COUNT : kv_types[i].second);

        std::string key = hft == HANDCRAFTED_KV_EMPTY_KEY
            ? ""
            : "my_key_" + std::to_string((hft == HANDCRAFTED_KV_DUPLICATE_KEY || hft == HANDCRAFTED_KV_NUL_KEY ? i/2 : i));
        if (hft == HANDCRAFTED_KV_NUL_KEY && i % 2 == 0) {
            key += std::string("\0x", 2);
        }

        if (hft == HANDCRAFTED_KV_BAD_KEY_SIZE) {
            const uint64_t n = -1;
            helper_write(file, n);
        } else {
            const uint64_t n = key.length();
            helper_write(file, n);
        }
        helper_write(file, key.data(), key.length());

        {
            const int32_t type32 = int32_t(type);
            helper_write(file, type32);
        }

        uint32_t data[16];
        for (int j = 0; j < 16; ++j) {
            data[j] = rng();
            if (type == GGUF_TYPE_STRING || type_arr == GGUF_TYPE_STRING) {
                data[j] |= 0x01010101; // avoid random null-termination of string
            }
        }

        if (type == GGUF_TYPE_STRING) {
            const uint64_t n = rng() % sizeof(data);
            helper_write(file, n);
            helper_write(file, data, n);
            continue;
        }

        if (type == GGUF_TYPE_ARRAY) {
            {
                const int32_t type32 = int32_t(type_arr);
                helper_write(file, type32);
            }
            if (type_arr == GGUF_TYPE_STRING) {
                const uint64_t nstr = rng() % (16 + 1);
                helper_write(file, nstr);
                for (uint64_t istr = 0; istr < nstr; ++istr) {
                    const uint64_t n = rng() % (sizeof(uint32_t) + 1);
                    helper_write(file, n);
                    helper_write(file, &data[istr], n);
                }
                continue;
            }
            const size_t type_size = gguf_type_size(type_arr);
            const uint64_t n = (rng() % sizeof(data)) / type_size;
            helper_write(file, n);
            helper_write(file, &data, n*type_size);
            continue;
        }

        helper_write(file, data, hft == HANDCRAFTED_KV_BAD_TYPE ? 1 : gguf_type_size(type));
    }

    if (hft == HANDCRAFTED_KV_BAD_ALIGN        || hft == HANDCRAFTED_KV_WRONG_TYPE_ALIGN ||
        hft == HANDCRAFTED_TENSORS_BAD_ALIGN   || hft == HANDCRAFTED_TENSORS_CUSTOM_ALIGN ||
        hft == HANDCRAFTED_DATA_BAD_ALIGN      || hft == HANDCRAFTED_DATA_CUSTOM_ALIGN) {

        const uint64_t n = strlen(GGUF_KEY_GENERAL_ALIGNMENT);
        helper_write(file, n);
        helper_write(file, GGUF_KEY_GENERAL_ALIGNMENT, n);

        // HANDCRAFTED_KV_WRONG_TYPE_ALIGN declares general.alignment with a non-UINT32 type,
        // which the loader must reject cleanly instead of aborting on an assertion
        const int32_t type = hft == HANDCRAFTED_KV_WRONG_TYPE_ALIGN ? int32_t(GGUF_TYPE_INT32) : int32_t(GGUF_TYPE_UINT32);
        helper_write(file, type);

        alignment = expect_context_not_null(hft) ? 1 : 13;
        helper_write(file, alignment);
    }

    if (hft < offset_has_tensors) {
        while (ftell(file) % alignment != 0) {
            const char pad = 0;
            helper_write(file, pad);
        }

        for (int i = 0; i < extra_bytes; ++i) {
            const char tmp = 0;
            helper_write(file, tmp);
        }
        rewind(file);
        return file;
    }

    if (hft == HANDCRAFTED_TENSORS_INCONSISTENT_ALIGN || hft == HANDCRAFTED_DATA_INCONSISTENT_ALIGN) {
        alignment = 1;
    }

    uint64_t offset = 0;
    for (int i = 0; i < int(tensor_configs.size()); ++i) {
        const ggml_type                          type  = hft == HANDCRAFTED_TENSORS_NBYTES_TOO_BIG ? GGML_TYPE_I64 : tensor_configs[i].first;
        const std::array<int64_t, GGML_MAX_DIMS> shape = tensor_configs[i].second;

        std::string name = "my_tensor";
        if (hft == HANDCRAFTED_TENSORS_NUL_NAME) {
            name += '\0';
        }
        if (hft != HANDCRAFTED_TENSORS_DUPLICATE_NAME) {
            name += "_" + std::to_string(i);
        }
        if (hft == HANDCRAFTED_TENSORS_BAD_NAME_SIZE) {
            name += "_with_a_very_long_name_which_is_longer_than_what_is_allowed_for_ggml_tensors";
            GGML_ASSERT(name.length() >= GGML_MAX_NAME);
        }
        {
            const uint64_t n = name.length();
            helper_write(file, n);
        }
        helper_write(file, name.data(), name.length());

        uint32_t n_dims = (hft == HANDCRAFTED_TENSORS_NE_TOO_BIG || hft == HANDCRAFTED_TENSORS_NBYTES_TOO_BIG) ? 2 : 1;
        for (int i = GGML_MAX_DIMS-1; i >= 1; --i) {
            if (shape[i] != 1) {
                n_dims = i + 1;
                break;
            }
        }
        if (hft == HANDCRAFTED_TENSORS_ZERO_DIM) {
            n_dims = 2;
        }
        if (hft == HANDCRAFTED_TENSORS_BAD_N_DIMS) {
            const uint32_t n_dims_bad = GGML_MAX_DIMS + 1;
            helper_write(file, n_dims_bad);
        } else {
            helper_write(file, n_dims);
        }

        if (hft == HANDCRAFTED_TENSORS_BAD_SHAPE) {
            const int64_t bad_dim = -1;
            for (uint32_t j = 0; j < n_dims; ++j) {
                helper_write(file, bad_dim);
            }
        } else if (hft == HANDCRAFTED_TENSORS_ZERO_DIM) {
            const int64_t zero_shape[2] = { shape[0], 0 };
            helper_write(file, zero_shape, 2*sizeof(int64_t));
        } else if (hft == HANDCRAFTED_TENSORS_NE_TOO_BIG){
            const int64_t big_dim = 4*int64_t(INT32_MAX);
            for (uint32_t j = 0; j < n_dims; ++j) {
                helper_write(file, big_dim);
            }
        } else if (hft == HANDCRAFTED_TENSORS_NBYTES_TOO_BIG){
            const size_t  big_ne  = SIZE_MAX/ggml_type_size(type);
            const int64_t big_dim = GGML_PAD(int64_t(1.01f*std::pow(big_ne, 1.0f/n_dims)) + 1, ggml_blck_size(type));
            for (uint32_t j = 0; j < n_dims; ++j) {
                helper_write(file, big_dim);
            }
        } else {
            helper_write(file, shape.data(), n_dims*sizeof(int64_t));
        }

        {
            const int32_t type32 = hft == HANDCRAFTED_TENSORS_BAD_TYPE ? GGML_TYPE_COUNT : int32_t(type);
            helper_write(file, type32);
        }

        if (hft == HANDCRAFTED_TENSORS_BAD_OFFSET) {
            const uint64_t bad_offset = -1;
            helper_write(file, bad_offset);
        } else {
            helper_write(file, offset);
        }

        int64_t ne = shape[0];
        for (uint32_t i = 1; i < n_dims; ++i) {
            ne *= shape[i];
        }
        if (hft == HANDCRAFTED_TENSORS_ZERO_DIM) {
            ne = 0;
        }

        offset += GGML_PAD(ggml_row_size(type, ne), (uint64_t) alignment);
    }

    while (ftell(file) % alignment != 0) {
        const char pad = 0;
        helper_write(file, pad);
    }

    if (hft >= offset_has_data) {
        rng.seed(seed + 1);
        uint64_t nbytes = offset;
        if (hft == HANDCRAFTED_DATA_NOT_ENOUGH_DATA) {
            nbytes -= 1;
        }
        if (hft == HANDCRAFTED_DATA_MEM_SIZE_OVERFLOW) {
            nbytes = 32;
        }
        for (uint64_t i = 0; i < nbytes; ++i) {
            const uint8_t random_byte = i % 256;
            helper_write(file, random_byte);
        }
    }

    for (int i = 0; i < extra_bytes; ++i) {
        const char tmp = 0;
        helper_write(file, tmp);
    }
    rewind(file);
    return file;
}

static bool handcrafted_check_header(const gguf_context * gguf_ctx, const unsigned int seed, const bool has_kv, const bool has_tensors, const bool alignment_defined) {
    if (!gguf_ctx) {
        return false;
    }

    std::mt19937 rng(seed);

    std::vector<tensor_config_t> tensor_configs;
    if (has_tensors) {
        tensor_configs = get_tensor_configs(rng);
    }
    std::vector<std::pair<enum gguf_type, enum gguf_type>> kv_types;
    if (has_kv) {
        kv_types = get_kv_types(rng);
    }

    bool ok = true;

    if (gguf_get_version(gguf_ctx) != GGUF_VERSION) {
        ok = false;
    }
    if (gguf_get_n_tensors(gguf_ctx) != int(tensor_configs.size())) {
        ok = false;
    }
    if (gguf_get_n_kv(gguf_ctx) != int(alignment_defined ? kv_types.size() + 1 : kv_types.size())) {
        ok = false;
    }

    return ok;
}

static bool handcrafted_check_kv(const gguf_context * gguf_ctx, const unsigned int seed, const bool has_tensors, const bool alignment_defined) {
    if (!gguf_ctx) {
        return false;
    }

    std::mt19937 rng(seed);

    std::vector<tensor_config_t> tensor_configs;
    if (has_tensors) {
        tensor_configs = get_tensor_configs(rng);
    }

    std::vector<std::pair<enum gguf_type, enum gguf_type>> kv_types = get_kv_types(rng);

    bool ok = true;

    for (int i = 0; i < int(kv_types.size()); ++i) {
        const enum gguf_type type     = gguf_type(kv_types[i].first);
        const enum gguf_type type_arr = gguf_type(kv_types[i].second);

        const std::string key = "my_key_" + std::to_string(i);

        uint32_t data[16];
        for (int j = 0; j < 16; ++j) {
            data[j] = rng();
            if (type == GGUF_TYPE_STRING || type_arr == GGUF_TYPE_STRING) {
                data[j] |= 0x01010101; // avoid random null-termination of string
            }
        }

        const char * data8 = reinterpret_cast<const char *>(data);
        const int id = gguf_find_key(gguf_ctx, key.c_str());

        if (type == GGUF_TYPE_STRING) {
            const char * str = gguf_get_val_str(gguf_ctx, id);
            const uint64_t n = strlen(str);
            const uint64_t n_expected = rng() % sizeof(data);
            if (n != n_expected) {
                ok = false;
                continue;
            }
            if (!std::equal(str, str + n, data8)) {
                ok = false;
            }
            continue;
        }

        if (type == GGUF_TYPE_ARRAY) {
            const size_t type_size = gguf_type_size(type_arr);
            const uint64_t arr_n = gguf_get_arr_n(gguf_ctx, id);

            if (type_arr == GGUF_TYPE_STRING) {
                const uint64_t nstr_expected = rng() % (16 + 1);
                if (arr_n != nstr_expected) {
                    ok = false;
                    continue;
                }
                for (uint64_t istr = 0; istr < nstr_expected; ++istr) {
                    const char * str = gguf_get_arr_str(gguf_ctx, id, istr);
                    const uint64_t n = strlen(str);
                    const uint64_t n_expected = rng() % (sizeof(uint32_t) + 1);

                    if (n != n_expected) {
                        ok = false;
                        continue;
                    }
                    const char * str_expected = reinterpret_cast<const char *>(&data[istr]);
                    if (strncmp(str, str_expected, n) != 0) {
                        ok = false;
                        continue;
                    }
                }
                continue;
            }

            const uint64_t arr_n_expected = (rng() % sizeof(data)) / type_size;
            if (arr_n != arr_n_expected) {
                ok = false;
                continue;
            }

            const char * data_gguf = reinterpret_cast<const char *>(gguf_get_arr_data(gguf_ctx, id));

            if (type_arr == GGUF_TYPE_BOOL) {
                for (size_t arr_i = 0; arr_i < arr_n; ++arr_i) {
                    if (bool(data8[arr_i]) != bool(data_gguf[arr_i])) {
                        ok = false;
                    }
                }
                continue;
            }

            if (!std::equal(data8, data8 + arr_n*type_size, data_gguf)) {
                ok = false;
            }
            continue;
        }

        const char * data_gguf = reinterpret_cast<const char *>(gguf_get_val_data(gguf_ctx, id));

        if (type == GGUF_TYPE_BOOL) {
            if (bool(*data8) != bool(*data_gguf)) {
                ok = false;
            }
            continue;
        }

        if (!std::equal(data8, data8 + gguf_type_size(type), data_gguf)) {
            ok = false;
        }
    }

    const uint32_t expected_alignment = alignment_defined ? 1 : GGUF_DEFAULT_ALIGNMENT;
    if (gguf_get_alignment(gguf_ctx) != expected_alignment) {
        ok = false;
    }

    return ok;
}

static bool handcrafted_check_tensors(const gguf_context * gguf_ctx, const unsigned int seed) {
    if (!gguf_ctx) {
        return false;
    }

    std::mt19937 rng(seed);

    std::vector<tensor_config_t> tensor_configs = get_tensor_configs(rng);

    // Call get_kv_types to get the same RNG state:
    get_kv_types(rng);

    bool ok = true;

    const int id_alignment = gguf_find_key(gguf_ctx, GGUF_KEY_GENERAL_ALIGNMENT);
    const uint32_t alignment = id_alignment >= 0 ? gguf_get_val_u32(gguf_ctx, id_alignment) : GGUF_DEFAULT_ALIGNMENT;

    uint64_t expected_offset = 0;
    for (int i = 0; i < int(tensor_configs.size()); ++i) {
        const ggml_type                          type  = tensor_configs[i].first;
        const std::array<int64_t, GGML_MAX_DIMS> shape = tensor_configs[i].second;

        const std::string name = "my_tensor_" + std::to_string(i);
        const int id = gguf_find_tensor(gguf_ctx, name.c_str());

        if (id >= 0) {
            if (std::string(gguf_get_tensor_name(gguf_ctx, id)) != name) {
                ok = false;
            }

            if (gguf_get_tensor_type(gguf_ctx, id) != type) {
                ok = false;
            }

            const int64_t * ne = gguf_get_tensor_ne(gguf_ctx, id);
            for (int j = 0; j < GGML_MAX_DIMS; ++j) {
                if (ne[j] != shape[j]) {
                    ok = false;
                }
            }
        } else {
            ok = false;
            continue;
        }

        const size_t offset = gguf_get_tensor_offset(gguf_ctx, id);

        if (offset != expected_offset) {
            ok = false;
        }

        int64_t ne = shape[0];
        for (size_t j = 1; j < GGML_MAX_DIMS; ++j) {
            ne *= shape[j];
        }
        expected_offset += GGML_PAD(ggml_row_size(type, ne), alignment);
    }

    return ok;
}

static bool handcrafted_check_tensor_data(const gguf_context * gguf_ctx, const unsigned int seed, FILE * file) {
    if (!gguf_ctx) {
        return false;
    }

    std::mt19937 rng(seed);

    std::vector<tensor_config_t> tensor_configs = get_tensor_configs(rng);

    bool ok = true;

    for (int i = 0; i < int(tensor_configs.size()); ++i) {
        const ggml_type                          type  = tensor_configs[i].first;
        const std::array<int64_t, GGML_MAX_DIMS> shape = tensor_configs[i].second;

        int64_t ne = shape[0];
        for (size_t j = 1; j < GGML_MAX_DIMS; ++j) {
            ne *= shape[j];
        }
        const size_t size = ggml_row_size(type, ne);

        const std::string name = "my_tensor_" + std::to_string(i);
        const size_t offset = gguf_get_tensor_offset(gguf_ctx, gguf_find_tensor(gguf_ctx, name.c_str()));

        std::vector<uint8_t> data(size);
        GGML_ASSERT(fseek(file, gguf_get_data_offset(gguf_ctx) + offset, SEEK_SET) == 0);
        GGML_ASSERT(fread(data.data(), 1, data.size(), file) == data.size());

        for (size_t j = 0; j < size; ++j) {
            const uint8_t expected_byte = (j + offset) % 256;
            if (data[j] != expected_byte) {
                ok = false;
            }
        }
    }

    return ok;
}

static std::pair<int, int> test_handcrafted_file(const unsigned int seed) {
    int npass = 0;
    int ntest = 0;

    const std::vector<handcrafted_file_type> hfts = {
        HANDCRAFTED_HEADER_BAD_MAGIC,
        HANDCRAFTED_HEADER_BAD_VERSION_0,
        HANDCRAFTED_HEADER_BAD_VERSION_1,
        HANDCRAFTED_HEADER_BAD_VERSION_FUTURE,
        HANDCRAFTED_HEADER_BAD_N_KV,
        HANDCRAFTED_HEADER_BAD_N_TENSORS,
        HANDCRAFTED_HEADER_EMPTY,

        HANDCRAFTED_KV_BAD_KEY_SIZE,
        HANDCRAFTED_KV_EMPTY_KEY,
        HANDCRAFTED_KV_BAD_TYPE,
        HANDCRAFTED_KV_DUPLICATE_KEY,
        HANDCRAFTED_KV_NUL_KEY,
        HANDCRAFTED_KV_BAD_ALIGN,
        HANDCRAFTED_KV_WRONG_TYPE_ALIGN,
        HANDCRAFTED_KV_SUCCESS,

        HANDCRAFTED_TENSORS_BAD_NAME_SIZE,
        HANDCRAFTED_TENSORS_BAD_N_DIMS,
        HANDCRAFTED_TENSORS_BAD_SHAPE,
        HANDCRAFTED_TENSORS_ZERO_DIM,
        HANDCRAFTED_TENSORS_NE_TOO_BIG,
        HANDCRAFTED_TENSORS_NBYTES_TOO_BIG,
        HANDCRAFTED_TENSORS_NBYTES_PAD_WRAP,
        HANDCRAFTED_TENSORS_BAD_TYPE,
        HANDCRAFTED_TENSORS_BAD_OFFSET,
        HANDCRAFTED_TENSORS_DUPLICATE_NAME,
        HANDCRAFTED_TENSORS_NUL_NAME,
        HANDCRAFTED_TENSORS_BAD_ALIGN,
        HANDCRAFTED_TENSORS_INCONSISTENT_ALIGN,
        HANDCRAFTED_TENSORS_SUCCESS,
        HANDCRAFTED_TENSORS_CUSTOM_ALIGN,

        HANDCRAFTED_DATA_NOT_ENOUGH_DATA,
        HANDCRAFTED_DATA_BAD_ALIGN,
        HANDCRAFTED_DATA_INCONSISTENT_ALIGN,
        HANDCRAFTED_DATA_MEM_SIZE_OVERFLOW,
        HANDCRAFTED_DATA_SUCCESS,
        HANDCRAFTED_DATA_CUSTOM_ALIGN,
    };

    for (enum handcrafted_file_type hft : hfts) {
        printf("%s: handcrafted_file_type=%s\n", __func__, handcrafted_file_type_name(hft).c_str());
        FILE * file = get_handcrafted_file(seed, hft);

#ifdef _WIN32
        if (!file) {
            printf("failed to create tmpfile(), needs elevated privileges on Windows");
            printf("skipping tests");
            continue;
        }
#else
        GGML_ASSERT(file);
#endif // _WIN32

        struct ggml_context * ctx = nullptr;
        struct gguf_init_params gguf_params = {
            /*no_alloc =*/ false,
            /*ctx      =*/ hft >= offset_has_data ? &ctx : nullptr,
        };

        struct gguf_context * gguf_ctx = gguf_init_from_file_ptr(file, gguf_params);

        if (expect_context_not_null(hft)) {
            printf("%s:   - context_not_null: ", __func__);
        } else {
            printf("%s:   - context_null: ", __func__);
        }
        if (bool(gguf_ctx) == expect_context_not_null(hft)) {
            printf("\033[1;32mOK\033[0m\n");
            npass++;
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
        ntest++;

        if (hft >= offset_has_data && !expect_context_not_null(hft)) {
            printf("%s:   - no_dangling_ggml_context_pointer: ", __func__);
            if (ctx) {
                printf("\033[1;31mFAIL\033[0m\n");
            } else {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            }
            ntest++;
        }

        const bool alignment_defined = hft == HANDCRAFTED_TENSORS_CUSTOM_ALIGN || hft == HANDCRAFTED_DATA_CUSTOM_ALIGN;

        if (expect_context_not_null(hft)) {
            printf("%s:   - check_header: ", __func__);
            if (handcrafted_check_header(gguf_ctx, seed, hft >= offset_has_kv, hft >= offset_has_tensors, alignment_defined)) {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ntest++;
        }

        if (expect_context_not_null(hft) && hft >= offset_has_kv) {
            printf("%s:   - check_kv: ", __func__);
            if (handcrafted_check_kv(gguf_ctx, seed, hft >= offset_has_tensors, alignment_defined)) {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ntest++;
        }

        // HANDCRAFTED_TENSORS_ZERO_DIM deliberately mangles the tensor shapes to 0 elements,
        // so only assert that it loads without crashing; skip the exact-geometry comparison.
        if (expect_context_not_null(hft) && hft >= offset_has_tensors && hft != HANDCRAFTED_TENSORS_ZERO_DIM) {
            printf("%s:   - check_tensors: ", __func__);
            if (handcrafted_check_tensors(gguf_ctx, seed)) {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ntest++;
        }

        if (expect_context_not_null(hft) && hft >= offset_has_data) {
            printf("%s:   - check_tensor_data: ", __func__);
            if (handcrafted_check_tensor_data(gguf_ctx, seed, file)) {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ntest++;
        }

        fclose(file);
        if (gguf_ctx) {
            ggml_free(ctx);
            gguf_free(gguf_ctx);
        }
        printf("\n");
    }


    return std::make_pair(npass, ntest);
}

struct random_gguf_context_result {
    struct gguf_context * gguf_ctx;
    struct ggml_context * ctx;
    ggml_backend_buffer_t buffer;
};

static struct random_gguf_context_result get_random_gguf_context(ggml_backend_t backend, const unsigned int seed) {
    std::mt19937 rng(seed);

    struct gguf_context * gguf_ctx = gguf_init_empty();

    for (int i = 0; i < 256; ++i) {
        const std::string key = "my_key_" + std::to_string(rng() % 1024);
        const enum gguf_type type = gguf_type(rng() % GGUF_TYPE_COUNT);

        switch (type) {
            case GGUF_TYPE_UINT8:   gguf_set_val_u8  (gguf_ctx, key.c_str(), rng() % (1 <<  7));             break;
            case GGUF_TYPE_INT8:    gguf_set_val_i8  (gguf_ctx, key.c_str(), rng() % (1 <<  7) - (1 <<  6)); break;
            case GGUF_TYPE_UINT16:  gguf_set_val_u16 (gguf_ctx, key.c_str(), rng() % (1 << 15));             break;
            case GGUF_TYPE_INT16:   gguf_set_val_i16 (gguf_ctx, key.c_str(), rng() % (1 << 15) - (1 << 14)); break;
            case GGUF_TYPE_UINT32:  gguf_set_val_u32 (gguf_ctx, key.c_str(), rng());                         break;
            case GGUF_TYPE_INT32:   gguf_set_val_i32 (gguf_ctx, key.c_str(), rng()             - (1 << 30)); break;
            case GGUF_TYPE_FLOAT32: gguf_set_val_f32 (gguf_ctx, key.c_str(), rng() % 1024      - 512);       break;
            case GGUF_TYPE_BOOL:    gguf_set_val_bool(gguf_ctx, key.c_str(), rng() % 2 == 0);                break;
            case GGUF_TYPE_STRING:  gguf_set_val_str (gguf_ctx, key.c_str(), std::to_string(rng()).c_str()); break;
            case GGUF_TYPE_UINT64:  gguf_set_val_u64 (gguf_ctx, key.c_str(), rng());                         break;
            case GGUF_TYPE_INT64:   gguf_set_val_i64 (gguf_ctx, key.c_str(), rng()             - (1 << 30)); break;
            case GGUF_TYPE_FLOAT64: gguf_set_val_f32 (gguf_ctx, key.c_str(), rng() % 1024      - 512);       break;
            case GGUF_TYPE_ARRAY: {
                const enum gguf_type type_arr = gguf_type(rng() % GGUF_TYPE_COUNT);
                const uint64_t ne = rng() % 1024;

                switch (type_arr) {
                    case GGUF_TYPE_UINT8:
                    case GGUF_TYPE_INT8:
                    case GGUF_TYPE_UINT16:
                    case GGUF_TYPE_INT16:
                    case GGUF_TYPE_UINT32:
                    case GGUF_TYPE_INT32:
                    case GGUF_TYPE_FLOAT32:
                    case GGUF_TYPE_BOOL:
                    case GGUF_TYPE_UINT64:
                    case GGUF_TYPE_INT64:
                    case GGUF_TYPE_FLOAT64: {
                        const size_t nbytes = ne*gguf_type_size(type_arr);
                        std::vector<uint32_t> random_data((nbytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
                        for (size_t j = 0; j < random_data.size(); ++j) {
                            random_data[j] = rng();
                            if (type_arr == GGUF_TYPE_BOOL) {
                                random_data[j] &= 0x01010101; // the sanitizer complains if booleans are not 0 or 1
                            }
                        }
                        gguf_set_arr_data(gguf_ctx, key.c_str(), type_arr, random_data.data(), ne);
                    } break;
                    case GGUF_TYPE_STRING: {
                        std::vector<std::string>  data_cpp(ne);
                        std::vector<const char *> data_c(ne);
                        for (size_t j = 0; j < data_cpp.size(); ++j) {
                            data_cpp[j] = std::to_string(rng());
                            data_c[j]   = data_cpp[j].c_str();
                        }
                        gguf_set_arr_str(gguf_ctx, key.c_str(), data_c.data(), ne);
                    } break;
                    case GGUF_TYPE_ARRAY: {
                        break; // not supported
                    }
                    case GGUF_TYPE_COUNT:
                    default: {
                        GGML_ABORT("fatal error");
                    }
                }
            } break;
            case GGUF_TYPE_COUNT:
            default: {
                GGML_ABORT("fatal error");
            }
        }
    }

    struct ggml_init_params ggml_params = {
        /*.mem_size   =*/ 256*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(ggml_params);

    for (int i = 0; i < 256; ++i) {
        const std::string name = "my_tensor_" + std::to_string(i);
        const enum ggml_type type = ggml_type(rng() % GGML_TYPE_COUNT);
        const size_t type_size = ggml_type_size(type);

        if (type_size == 0) {
            continue;
        }

        const int n_dims = 1 + rng() % GGML_MAX_DIMS;
        int64_t ne[GGML_MAX_DIMS];
        ne[0] = (1 + rng() % 10) * ggml_blck_size(type);
        for (int j = 1; j < n_dims; ++j) {
            ne[j] = 1 + rng() % 10;
        }

        struct ggml_tensor * tensor = ggml_new_tensor(ctx, type, n_dims, ne);
        ggml_set_name(tensor, name.c_str());
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const size_t nbytes = ggml_nbytes(t);
        std::vector<uint32_t> random_data((nbytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
        for (size_t j = 0; j < random_data.size(); ++j) {
            random_data[j] = rng();
        }
        ggml_backend_tensor_set(t, random_data.data(), 0, nbytes);

        gguf_add_tensor(gguf_ctx, t);
    }

    return {gguf_ctx, ctx, buf};
}

static bool all_kv_in_other(const gguf_context * ctx, const gguf_context * other) {
    bool ok = true;

    const int n_kv = gguf_get_n_kv(ctx);
    for (int id = 0; id < n_kv; ++id) {
        const char * name = gguf_get_key(ctx, id);

        const int idx_other = gguf_find_key(other, name);
        if (idx_other < 0) {
            ok = false;
            continue;
        }

        const gguf_type type = gguf_get_kv_type(ctx, id);
        if (type != gguf_get_kv_type(other, idx_other)) {
            ok = false;
            continue;
        }

        if (type == GGUF_TYPE_ARRAY) {
            const size_t arr_n = gguf_get_arr_n(ctx, id);
            if (arr_n != gguf_get_arr_n(other, idx_other)) {
                ok = false;
                continue;
            }

            const gguf_type type_arr = gguf_get_arr_type(ctx, id);
            if (type_arr != gguf_get_arr_type(other, idx_other)) {
                ok = false;
                continue;
            }

            if (type_arr == GGUF_TYPE_BOOL) {
                const int8_t * data       = reinterpret_cast<const int8_t *>(gguf_get_arr_data(ctx,   id));
                const int8_t * data_other = reinterpret_cast<const int8_t *>(gguf_get_arr_data(other, idx_other));
                for (size_t arr_i = 0; arr_i < arr_n; ++arr_i) {
                    if (bool(data[arr_i]) != bool(data_other[arr_i])) {
                        ok = false;
                    }
                }
                continue;
            }

            if (type_arr == GGUF_TYPE_STRING) {
                for (size_t arr_i = 0; arr_i < arr_n; ++arr_i) {
                    const std::string str       = gguf_get_arr_str(ctx,   id,       arr_i);
                    const std::string str_other = gguf_get_arr_str(other, idx_other, arr_i);
                    if (str != str_other) {
                        ok = false;
                    }
                }
                continue;
            }

            const int8_t * data       = reinterpret_cast<const int8_t *>(gguf_get_arr_data(ctx,   id));
            const int8_t * data_other = reinterpret_cast<const int8_t *>(gguf_get_arr_data(other, idx_other));
            if (!std::equal(data, data + arr_n*gguf_type_size(type_arr), data_other)) {
                ok = false;
            }
            continue;
        }

        if (type == GGUF_TYPE_STRING) {
            const std::string str       = gguf_get_val_str(ctx,   id);
            const std::string str_other = gguf_get_val_str(other, idx_other);
            if (str != str_other) {
                ok = false;
            }
            continue;
        }

        const char * data       = reinterpret_cast<const char *>(gguf_get_val_data(ctx,   id));
        const char * data_other = reinterpret_cast<const char *>(gguf_get_val_data(other, idx_other));
        if (!std::equal(data, data + gguf_type_size(type), data_other)) {
            ok = false;
        }
    }

    return ok;
}

static bool all_tensors_in_other(const gguf_context * ctx, const gguf_context * other) {
    bool ok = true;

    const int n_tensors = gguf_get_n_tensors(ctx);
    for (int id = 0; id < n_tensors; ++id) {
        const std::string name = gguf_get_tensor_name(ctx, id);

        const int idx_other = gguf_find_tensor(other, name.c_str());
        if (id != idx_other) {
            ok = false;
            if (idx_other < 0) {
                continue;
            }
        }

        const ggml_type type = gguf_get_tensor_type(ctx, id);
        if (type != gguf_get_tensor_type(other, id)) {
            ok = false;
        }

        const size_t offset = gguf_get_tensor_offset(ctx, id);
        if (offset != gguf_get_tensor_offset(other, id)) {
            ok = false;
        }
    }

    return ok;
}

static bool same_tensor_data(const struct ggml_context * orig, const struct ggml_context * read) {
    bool ok = true;

    struct ggml_tensor * t_orig = ggml_get_first_tensor(orig);
    struct ggml_tensor * t_read = ggml_get_first_tensor(read);

    if (std::string(t_read->name) != "GGUF tensor data binary blob") {
        return false;
    }
    t_read = ggml_get_next_tensor(read, t_read);

    while (t_orig) {
        if (!t_read) {
            ok = false;
            break;
        }

        const size_t nbytes = ggml_nbytes(t_orig);
        if (ggml_nbytes(t_read) != nbytes) {
            ok = false;
            break;
        }
        std::vector<char> data_orig(nbytes);
        ggml_backend_tensor_get(t_orig, data_orig.data(), 0, nbytes);
        if (!std::equal(data_orig.data(), data_orig.data() + nbytes, reinterpret_cast<const char *>(t_read->data))) {
            ok = false;
        }

        t_orig = ggml_get_next_tensor(orig, t_orig);
        t_read = ggml_get_next_tensor(read, t_read);
    }
    if (t_read) {
        ok = false;
    }

    return ok;
}

enum roundtrip_read_mode {
    ROUNDTRIP_READ_MODE_FILE,
    ROUNDTRIP_READ_MODE_FILE_OFFSET, // GGUF embedded after some bytes of a bigger file
    ROUNDTRIP_READ_MODE_BUFFER,
    ROUNDTRIP_READ_MODE_CALLBACK,
};

static const char * roundtrip_read_mode_name(const roundtrip_read_mode mode) {
    switch (mode) {
        case ROUNDTRIP_READ_MODE_FILE:        return "file";
        case ROUNDTRIP_READ_MODE_FILE_OFFSET: return "file_offset";
        case ROUNDTRIP_READ_MODE_BUFFER:      return "buffer";
        case ROUNDTRIP_READ_MODE_CALLBACK:    return "callback";
    }

    GGML_ABORT("fatal error");
}

static std::pair<int, int> test_roundtrip(
        ggml_backend_dev_t dev, const unsigned int seed, const bool only_meta,
        const roundtrip_read_mode read_mode) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    printf("%s: device=%s, backend=%s, only_meta=%s, read_mode=%s\n",
        __func__, ggml_backend_dev_description(dev), ggml_backend_name(backend),
        only_meta ? "yes" : "no", roundtrip_read_mode_name(read_mode));

    int npass = 0;
    int ntest = 0;

    struct gguf_context * gguf_ctx_0;
    struct ggml_context * ctx_0;
    ggml_backend_buffer_t bbuf;
    {
        struct random_gguf_context_result result = get_random_gguf_context(backend, seed);
        gguf_ctx_0 = result.gguf_ctx;
        ctx_0      = result.ctx;
        bbuf       = result.buffer;
    }

    FILE * file = tmpfile();

#ifdef _WIN32
    if (!file) {
        printf("failed to create tmpfile(), needs elevated privileges on Windows");
        printf("skipping tests");
        return std::make_pair(0, 0);
    }
#else
    GGML_ASSERT(file);
#endif // _WIN32

    // not a multiple of any alignment, so the data section padding must be relative to the GGUF start
    const long prefix = read_mode == ROUNDTRIP_READ_MODE_FILE_OFFSET ? 7 : 0;
    for (long i = 0; i < prefix; ++i) {
        fputc(0xAB, file);
    }

    gguf_write_to_file_ptr(gguf_ctx_0, file, only_meta);
    rewind(file);

    struct ggml_context * ctx_1 = nullptr;
    struct gguf_init_params gguf_params = {
        /*no_alloc =*/ false,
        /*ctx      =*/ only_meta ? nullptr : &ctx_1,
    };
    struct gguf_context * gguf_ctx_1 = nullptr;
    const std::vector<uint8_t> data = read_mode == ROUNDTRIP_READ_MODE_FILE
        ? std::vector<uint8_t>()
        : read_file_to_buffer(file);

    if (read_mode == ROUNDTRIP_READ_MODE_BUFFER) {
        gguf_ctx_1 = gguf_init_from_buffer(data.data(), data.size(), gguf_params);
    } else if (read_mode == ROUNDTRIP_READ_MODE_CALLBACK) {
        callback_reader_data reader = {
            /*.data = */ data.data(),
            /*.size = */ data.size(),
        };
        gguf_ctx_1 = gguf_init_from_callback(read_buffer_callback, &reader, 4096, 4ull << 30 /* 4GB */, gguf_params);
    } else {
        GGML_ASSERT(fseek(file, prefix, SEEK_SET) == 0);
        gguf_ctx_1 = gguf_init_from_file_ptr(file, gguf_params);
    }

    printf("%s: same_version: ", __func__);
    if (gguf_get_version(gguf_ctx_0) == gguf_get_version(gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: same_n_kv: ", __func__);
    if (gguf_get_n_kv(gguf_ctx_0) == gguf_get_n_kv(gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: same_n_tensors: ", __func__);
    if (gguf_get_n_tensors(gguf_ctx_0) == gguf_get_n_tensors(gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_orig_kv_in_read: ", __func__);
    if (all_kv_in_other(gguf_ctx_0, gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_read_kv_in_orig: ", __func__);
    if (all_kv_in_other(gguf_ctx_1, gguf_ctx_0)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_orig_tensors_in_read: ", __func__);
    if (all_tensors_in_other(gguf_ctx_0, gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_read_tensors_in_orig: ", __func__);
    if (all_tensors_in_other(gguf_ctx_1, gguf_ctx_0)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    if (!only_meta) {
        printf("%s: same_tensor_data: ", __func__);
        if (same_tensor_data(ctx_0, ctx_1)) {
            printf("\033[1;32mOK\033[0m\n");
            npass++;
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
        ntest++;
    }

    ggml_backend_buffer_free(bbuf);
    ggml_free(ctx_0);
    ggml_free(ctx_1);
    gguf_free(gguf_ctx_0);
    gguf_free(gguf_ctx_1);
    ggml_backend_free(backend);
    fclose(file);

    printf("\n");
    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_gguf_set_kv(ggml_backend_dev_t dev, const unsigned int seed) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    printf("%s: device=%s, backend=%s\n", __func__, ggml_backend_dev_description(dev), ggml_backend_name(backend));

    int npass = 0;
    int ntest = 0;

    struct gguf_context * gguf_ctx_0;
    struct ggml_context * ctx_0;
    ggml_backend_buffer_t bbuf_0;
    {
        struct random_gguf_context_result result = get_random_gguf_context(backend, seed);
        gguf_ctx_0 = result.gguf_ctx;
        ctx_0      = result.ctx;
        bbuf_0     = result.buffer;
    }

    struct gguf_context * gguf_ctx_1;
    struct ggml_context * ctx_1;
    ggml_backend_buffer_t bbuf_1;
    {
        struct random_gguf_context_result result = get_random_gguf_context(backend, seed + 1);
        gguf_ctx_1 = result.gguf_ctx;
        ctx_1      = result.ctx;
        bbuf_1     = result.buffer;
    }

    struct gguf_context * gguf_ctx_2 = gguf_init_empty();

    gguf_set_kv(gguf_ctx_1, gguf_ctx_0);
    gguf_set_kv(gguf_ctx_2, gguf_ctx_0);

    printf("%s: same_n_kv: ", __func__);
    if (gguf_get_n_kv(gguf_ctx_0) == gguf_get_n_kv(gguf_ctx_2)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_kv_0_in_1: ", __func__);
    if (all_kv_in_other(gguf_ctx_0, gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_kv_0_in_2: ", __func__);
    if (all_kv_in_other(gguf_ctx_0, gguf_ctx_2)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    gguf_set_kv(gguf_ctx_0, gguf_ctx_1);

    printf("%s: same_n_kv_after_double_copy: ", __func__);
    if (gguf_get_n_kv(gguf_ctx_0) == gguf_get_n_kv(gguf_ctx_1)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    printf("%s: all_kv_1_in_0_after_double_copy: ", __func__);
    if (all_kv_in_other(gguf_ctx_1, gguf_ctx_0)) {
        printf("\033[1;32mOK\033[0m\n");
        npass++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }
    ntest++;

    ggml_backend_buffer_free(bbuf_0);
    ggml_backend_buffer_free(bbuf_1);
    ggml_free(ctx_0);
    ggml_free(ctx_1);
    gguf_free(gguf_ctx_0);
    gguf_free(gguf_ctx_1);
    gguf_free(gguf_ctx_2);
    ggml_backend_free(backend);

    printf("\n");
    return std::make_pair(npass, ntest);
}



// A complete tiny model lets metadata planning run with inaccessible payload pages.
static std::pair<int, int> test_memory_plan() {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * name) {
        ++total;
        if (value) ++pass;
        else fprintf(stderr, "memory plan: %s failed\n", name);
    };
    for (bool experts : {false, true}) {
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * meta = gguf_init_empty();
        gguf_set_val_str(meta, "general.architecture", "llama");
        gguf_set_val_u32(meta, "general.alignment", 4096);
        gguf_set_val_str(meta, "tokenizer.ggml.model", "none");
        gguf_set_val_u32(meta, "llama.vocab_size", 16);
        gguf_set_val_u32(meta, "llama.context_length", 64);
        gguf_set_val_u32(meta, "llama.embedding_length", 32);
        gguf_set_val_u32(meta, "llama.block_count", 1);
        gguf_set_val_u32(meta, "llama.feed_forward_length", 64);
        gguf_set_val_u32(meta, "llama.attention.head_count", 4);
        gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        // Re-read the header to apply the serialized alignment to the writer context.
        std::vector<uint8_t> initial(gguf_get_meta_size(meta));
        gguf_get_meta_data(meta, initial.data());
        auto * aligned_meta = gguf_init_from_buffer(initial.data(), initial.size(), {true, nullptr});
        gguf_free(meta);
        meta = aligned_meta;
        if (!meta) std::abort();
        size_t payload = 0;
        auto tensor = [&](const char * name, int64_t a, int64_t b = 1, int64_t c = 1) {
            auto * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
            ggml_set_name(value, name);
            gguf_add_tensor(meta, value);
            payload += GGML_PAD(ggml_nbytes(value), 4096);
        };
        tensor("token_embd.weight", 32, 16);
        tensor("output_norm.weight", 32);
        tensor("output.weight", 32, 16);
        tensor("blk.0.attn_norm.weight", 32);
        if (experts) {
            tensor("blk.0.attn_q.weight", 32, 32);
            tensor("blk.0.attn_k.weight", 32, 32);
            tensor("blk.0.attn_v.weight", 32, 32);
        } else {
            tensor("blk.0.attn_qkv.weight", 32, 96);
        }
        tensor("blk.0.attn_output.weight", 32, 32);
        tensor("blk.0.ffn_norm.weight", 32);
        if (experts) {
            gguf_set_val_u32(meta, "llama.expert_count", 2);
            gguf_set_val_u32(meta, "llama.expert_used_count", 1);
            tensor("blk.0.ffn_gate_inp.weight", 32, 2);
            tensor("blk.0.ffn_gate_exps.weight", 32, 64, 2);
            tensor("blk.0.ffn_up_exps.weight", 32, 64, 2);
            tensor("blk.0.ffn_down_exps.weight", 64, 32, 2);
        } else {
            tensor("blk.0.ffn_gate.weight", 32, 64);
            tensor("blk.0.ffn_up.weight", 32, 64);
            tensor("blk.0.ffn_down.weight", 64, 32);
        }
        const size_t header = gguf_get_meta_size(meta);
        const size_t length = header + payload;
        auto fill_weights = [&](uint8_t * mapping) {
            gguf_get_meta_data(meta, mapping);
            for (int64_t i = 0; i < gguf_get_n_tensors(meta); ++i) {
                const auto name = std::string(gguf_get_tensor_name(meta, i));
                auto * values = reinterpret_cast<float *>(mapping + header + gguf_get_tensor_offset(meta, i));
                for (size_t j = 0; j < gguf_get_tensor_size(meta, i)/sizeof(float); ++j) {
                    values[j] = name.find("norm") == std::string::npos ? 0.1f*sinf((float) (j + 17*i)) : 1.0f;
                }
            }
        };
#if defined(_WIN32)
        auto * mapping = static_cast<uint8_t *>(VirtualAlloc(nullptr, length, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!mapping) std::abort();
        fill_weights(mapping);
        DWORD previous = 0;
        if (!VirtualProtect(mapping + header, payload, PAGE_NOACCESS, &previous)) std::abort();
#else
        auto * mapping = static_cast<uint8_t *>(mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (mapping == MAP_FAILED) std::abort();
        fill_weights(mapping);
        if (mprotect(mapping + header, payload, PROT_NONE) != 0) std::abort();
#endif
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.no_host = true;
        auto cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = 16;
        cp.n_ubatch = 16;
        cp.n_outputs_max = 1;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = false;
        cp.op_offload = false;
        std::vector<llama_model_tensor_view> views;
        if (experts) {
            const int count = llama_model_describe_expert_parts(mapping, length, nullptr, 0);
            check(count == 3, "expert bank metadata");
            std::vector<llama_model_tensor_part> parts(count > 0 ? count : 0);
            llama_model_describe_expert_parts(mapping, length, parts.data(), parts.size());
            // Names must outlive the plan, so use the GGUF's stable tensor names.
            for (const auto & part : parts) {
                const int index = gguf_find_tensor(meta, part.name);
                views.push_back({gguf_get_tensor_name(meta, index), mapping + part.offset, (size_t)part.size});
            }
        }
        llama_memory_plan plan{sizeof(llama_memory_plan), 1};
        ggml_backend_buffer_diagnostics before{}, after{};
        ggml_backend_get_buffer_diagnostics(&before);
        const auto count = llama_memory_plan_from_buffer_view(mapping, length, views.data(), views.size(), mp, cp, &plan, nullptr, 0);
        check(count > 0, "planning protected payload");
        std::vector<llama_memory_plan_buffer> buffers(count > 0 ? count : 0);
        check(llama_memory_plan_from_buffer_view(mapping, length, views.data(), views.size(), mp, cp, &plan, buffers.data(), buffers.size()) == count, "stable plan");
        uint64_t borrowed = 0, output = 0, compute = 0;
        for (const auto & buffer : buffers) {
            borrowed += buffer.borrowed_model_bytes;
            output += buffer.output_bytes;
            compute += buffer.compute_bytes;
            check(buffer.owned_model_bytes == 0, "borrowed CPU weights");
        }
        check(borrowed > 0 && output > 0 && compute > 0, "complete plan categories");
        ggml_backend_get_buffer_diagnostics(&after);
        check(before.owned_host_bytes == after.owned_host_bytes && before.owned_device_bytes == after.owned_device_bytes,
            "no retained payload allocation");
        // The plan must also bound real prefill/decode with immutable payload pages.
#if defined(_WIN32)
        if (!VirtualProtect(mapping + header, payload, PAGE_READONLY, &previous)) std::abort();
#else
        if (mprotect(mapping + header, payload, PROT_READ) != 0) std::abort();
#endif
        auto * real_model = experts
            ? llama_model_load_from_expert_views(mapping, length, views.data(), views.size(), mp)
            : llama_model_load_from_buffer_view(mapping, length, mp);
        check(real_model != nullptr, "real borrowed model");
        auto * real_context = real_model ? llama_init_from_model(real_model, cp) : nullptr;
        check(real_context != nullptr, "real context");
        if (real_context) {
            llama_token tokens[16] = {};
            for (int i = 0; i < 16; ++i) tokens[i] = i;
            check(llama_decode(real_context, llama_batch_get_one(tokens, 16)) == 0, "real prefill");
            for (int i = 0; i < 3; ++i)
                check(llama_decode(real_context, llama_batch_get_one(tokens, 1)) == 0, "real generation");
            llama_synchronize(real_context);
            ggml_backend_get_buffer_diagnostics(&after);
            ggml_backend_allocation_diagnostics allocations{};
            ggml_backend_get_allocation_diagnostics(&allocations);
            uint64_t planned = 0;
            for (const auto & buffer : buffers)
                planned += buffer.context_bytes + buffer.compute_bytes + buffer.output_bytes + buffer.scratch_bytes;
            fprintf(stderr, "plan-bound-check: planned=%llu buffers=%llu scratch=%llu\n",
                (unsigned long long)planned, (unsigned long long)(after.owned_host_bytes - before.owned_host_bytes),
                (unsigned long long)allocations.current[GGML_BACKEND_ALLOCATION_CPU_SCRATCH]);
            check(after.owned_host_bytes - before.owned_host_bytes + allocations.current[GGML_BACKEND_ALLOCATION_CPU_SCRATCH] <= planned,
                "real state/workspace bounded by plan");
            check(after.protected_copy_attempts == before.protected_copy_attempts, "no protected expert transfer");
            llama_free(real_context);
        }
        if (real_model) llama_model_free(real_model);
        if (experts && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            mp.n_gpu_layers = 2;
            auto * gpu_model = llama_model_load_from_expert_views(mapping, length, views.data(), views.size(), mp);
            auto * baseline = gpu_model ? llama_init_from_model(gpu_model, cp) : nullptr;
            cp.moe_cache_slots = 2;
            cp.moe_cache_size = 4*1024*1024;
            auto * cached = gpu_model ? llama_init_from_model(gpu_model, cp) : nullptr;
            check(baseline && cached, "GPU contexts with and without expert slots");
            if (baseline && cached) {
                auto device_context_bytes = [](llama_context * context) {
                    size_t bytes = 0;
                    for (const auto & [buft, breakdown] : llama_get_memory_breakdown(context)) {
                        if (!ggml_backend_buft_is_host(buft)) bytes += breakdown.context;
                    }
                    return bytes;
                };
                check(device_context_bytes(cached) > device_context_bytes(baseline),
                    "bounded expert slots allocated and charged as device context memory");
                bool close = true;
                for (llama_token token : {1, 3, 1, 3}) {
                    const auto batch = llama_batch_get_one(&token, 1);
                    if (llama_decode(baseline, batch) != 0 || llama_decode(cached, batch) != 0) {
                        close = false;
                        break;
                    }
                    const auto * a = llama_get_logits(baseline);
                    const auto * b = llama_get_logits(cached);
                    for (int i = 0; i < 16; ++i) {
                        close &= std::isfinite(a[i]) && std::isfinite(b[i]) && fabsf(a[i] - b[i]) < 1e-3f;
                    }
                }
                check(close, "GPU cached logits agree with protected CPU expert inference");
            }
            llama_free(cached);
            llama_free(baseline);
            llama_model_free(gpu_model);
            mp.n_gpu_layers = 0;
            cp.moe_cache_slots = 0;
            cp.moe_cache_size = 0;
        }
        ggml_backend_get_buffer_diagnostics(&after);
        check(after.owned_host_bytes == before.owned_host_bytes && after.borrowed_bytes == before.borrowed_bytes,
            "allocation release returns to baseline");
        plan.version = 999;
        check(llama_memory_plan_from_buffer_view(mapping, length, nullptr, 0, mp, cp, &plan, nullptr, 0) == -1, "ABI mismatch");
#if defined(_WIN32)
        VirtualFree(mapping, 0, MEM_RELEASE);
#else
        munmap(mapping, length);
#endif
        gguf_free(meta);
        ggml_free(ctx);
    }
    return {pass, total};
}

// Expert descriptors and copying must remain independent of model allocation and weight residency.
static std::pair<int, int> test_expert_parts() {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * name) {
        ++total;
        if (value) ++pass;
        else fprintf(stderr, "expert paging: %s failed\n", name);
    };
    for (bool fused : {false, true}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4}) {
            ggml_context * ctx = ggml_init({1024*1024, nullptr, true});
            gguf_context * meta = gguf_init_empty();
            gguf_set_val_str(meta, "general.architecture", "qwen3next");
            gguf_set_val_u32(meta, "qwen3next.expert_count", 3);
            std::vector<const char *> names = fused
                ? std::vector<const char *>{"blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight"}
                : std::vector<const char *>{"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"};
            size_t bytes = 0;
            for (const auto * name : names) {
                auto * tensor = ggml_new_tensor_3d(ctx, type, 256, 32, 3);
                ggml_set_name(tensor, name);
                gguf_add_tensor(meta, tensor);
                bytes += GGML_PAD(ggml_nbytes(tensor), 32);
                if (type == GGML_TYPE_NVFP4) {
                    const std::string base(name, strlen(name) - strlen(".weight"));
                    for (const char * suffix : {".scale", ".input_scale"}) {
                        auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
                        ggml_set_name(scale, (base + suffix).c_str());
                        gguf_add_tensor(meta, scale);
                        bytes += GGML_PAD(ggml_nbytes(scale), 32);
                    }
                }
            }
            const size_t header = gguf_get_meta_size(meta);
            std::vector<uint8_t> source(header+bytes, 0);
            gguf_get_meta_data(meta, source.data());
            std::vector<llama_model_tensor_part> parts(names.size());
            check(llama_model_describe_expert_parts(source.data(), source.size(), nullptr, 0) == (int)names.size(), "bank count");
            check(llama_model_describe_expert_parts(source.data(), source.size(), parts.data(), parts.size()) == (int)names.size(), "bank metadata");
            const auto last = gguf_get_n_tensors(meta) - 1;
            const auto payload_end = header + gguf_get_tensor_offset(meta, last) + gguf_get_tensor_size(meta, last);
            check(llama_model_describe_expert_parts(source.data(), payload_end-1, nullptr, 0) == -1, "truncated expert tensor");
            for (size_t i=0; i<parts.size(); ++i) {
                const auto & part = parts[i];
                check(std::string(part.name) == names[i] && part.ne[2] == 3 && part.type == type, "preserved layout");
                std::vector<uint8_t> dest(part.size, 0x5a);
                check(!llama_model_copy_expert_part(source.data(), source.size(), &part, dest.data(), dest.size(),
                    [](float, void *) { return false; }, nullptr), "cancel before payload read");
                check(dest.front() == 0x5a && dest.back() == 0x5a, "cancellation leaves destination untouched");
                check(llama_model_copy_expert_part(source.data(), source.size(), &part, dest.data(), dest.size(), nullptr, nullptr), "copy bank");
                check(std::memcmp(dest.data(), source.data()+part.offset, part.size) == 0, "exact quantized copy");
                check(!llama_model_copy_expert_part(source.data(), source.size(), &part, dest.data(), dest.size()-1, nullptr, nullptr), "short destination");
                check(!llama_model_copy_expert_part(source.data(), source.size(), &part, source.data()+part.offset, part.size, nullptr, nullptr), "overlapping destination");
                auto invalid = part;
                ++invalid.ne[1];
                check(!llama_model_copy_expert_part(source.data(), source.size(), &invalid, dest.data(), dest.size(), nullptr, nullptr), "changed dimensions");
                invalid = part;
                invalid.offset = UINT64_MAX;
                check(!llama_model_copy_expert_part(source.data(), source.size(), &invalid, dest.data(), dest.size(), nullptr, nullptr), "invalid source range");
            }
            std::vector<llama_model_tensor_view> views;
            for (const auto & part : parts) views.push_back({part.name, source.data()+part.offset, (size_t)part.size});
            auto params = llama_model_default_params();
            check(llama_model_load_from_expert_views(source.data(), source.size(), views.data(), views.size()-1, params) == nullptr, "missing view");
            auto saved = views[0];
            views[0].data = nullptr;
            check(llama_model_load_from_expert_views(source.data(), source.size(), views.data(), views.size(), params) == nullptr, "null view");
            views[0] = saved;
            --views[0].size;
            check(llama_model_load_from_expert_views(source.data(), source.size(), views.data(), views.size(), params) == nullptr, "wrong view size");
            views[0] = saved;
            views[1].name = views[0].name;
            check(llama_model_load_from_expert_views(source.data(), source.size(), views.data(), views.size(), params) == nullptr, "duplicate view");
            gguf_free(meta);
            ggml_free(ctx);
        }
    }

    {
        ggml_context * ctx = ggml_init({1024*1024, nullptr, true});
        gguf_context * meta = gguf_init_empty();
        gguf_set_val_str(meta, "general.architecture", "qwen3next");
        gguf_set_val_u32(meta, "qwen3next.expert_count", 2);
        auto * tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 1024, 2);
        ggml_set_name(tensor, "blk.0.ffn_up_exps.weight");
        gguf_add_tensor(meta, tensor);
        const size_t header = gguf_get_meta_size(meta);
        std::vector<uint8_t> source(header+ggml_nbytes(tensor), 0);
        gguf_get_meta_data(meta, source.data());
        llama_model_tensor_part part;
        check(llama_model_describe_expert_parts(source.data(), source.size(), &part, 1) == 1, "large bank metadata");
        std::vector<uint8_t> dest(part.size, 0x5a);
        int callbacks = 0;
        check(!llama_model_copy_expert_part(source.data(), source.size(), &part, dest.data(), dest.size(),
            [](float, void * value) { return ++*static_cast<int *>(value) == 1; }, &callbacks), "cancel between chunks");
        check(callbacks == 2 && dest.front() == 0 && dest.back() == 0x5a, "bounded partial copy");
        const float invalid = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(source.data()+part.offset, &invalid, sizeof(invalid));
        check(!llama_model_copy_expert_part(source.data(), source.size(), &part, dest.data(), dest.size(), nullptr, nullptr), "reject invalid expert payload");
        gguf_free(meta);
        ggml_free(ctx);
    }

    // MUL_MAT_ID must touch only the routed expert. Other complete expert ranges
    // are inaccessible, which catches eager reads instead of relying on RSS measurements.
#if defined(_WIN32)
    SYSTEM_INFO system_info;
    GetSystemInfo(&system_info);
    const size_t expert_bytes = system_info.dwPageSize;
#else
    const size_t expert_bytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
    const size_t expert_elements = expert_bytes / sizeof(float);
    const int64_t width = static_cast<int64_t>(expert_elements / 4);
#if defined(_WIN32)
    auto * bank = static_cast<float *>(VirtualAlloc(nullptr, 3*expert_bytes, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE));
#else
    auto * bank = static_cast<float *>(mmap(nullptr, 3*expert_bytes, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0));
    if (bank == MAP_FAILED) bank = nullptr;
#endif
    check(bank != nullptr, "protected bank allocation");
    if (bank != nullptr) {
        std::fill(bank+expert_elements, bank+2*expert_elements, 1.0f);
#if defined(_WIN32)
        DWORD old;
        check(VirtualProtect(bank, expert_bytes, PAGE_NOACCESS, &old) != 0, "protect first expert");
        check(VirtualProtect(bank+2*expert_elements, expert_bytes, PAGE_NOACCESS, &old) != 0, "protect last expert");
#else
        check(mprotect(bank, expert_bytes, PROT_NONE) == 0, "protect first expert");
        check(mprotect(bank+2*expert_elements, expert_bytes, PROT_NONE) == 0, "protect last expert");
#endif
        ggml_context * ctx = ggml_init({4*1024*1024, nullptr, false});
        auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 4, 3);
        weights->data = bank;
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, 1);
        std::fill(static_cast<float *>(input->data), static_cast<float *>(input->data)+width, 1.0f);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
        *static_cast<int32_t *>(ids->data) = 1;
        auto * output = ggml_mul_mat_id(ctx, weights, input, ids);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        check(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS, "selected expert compute");
        check(static_cast<float *>(output->data)[0] == static_cast<float>(width), "selected expert result");
        ggml_set_param(input);
        auto * loss = ggml_sum(ctx, output);
        ggml_set_loss(loss);
        auto * backward = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(backward, loss);
        ggml_build_backward_expand(ctx, backward, nullptr);
        ggml_graph_reset(backward);
        check(ggml_graph_compute_with_ctx(ctx, backward, 2) == GGML_STATUS_SUCCESS, "selected expert input gradient");
        auto * dx = ggml_graph_get_grad(backward, input);
        check(static_cast<float *>(dx->data)[0] == 4.0f, "selected expert gradient value");
        check(ggml_graph_get_grad(backward, weights) == nullptr, "no frozen expert gradient");
        check(bank[expert_elements] == 1.0f, "base remains immutable");
        ggml_free(ctx);
#if defined(_WIN32)
        VirtualFree(bank, 0, MEM_RELEASE);
#else
        munmap(bank, 3*expert_bytes);
#endif
    }
    fprintf(stdout, "expert paging: %d/%d passed\n", pass, total);
    return {pass, total};
}

static std::pair<int, int> test_quantized_expert_gradients() {
    int pass = 0, total = 0;
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
      for (bool routed : {false, true}) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, false});
        auto * weights = ggml_new_tensor_3d(ctx, type, 256, 3, 4);
        std::vector<float> source(256*3*4);
        for (size_t i = 0; i < source.size(); ++i) source[i] = sinf((float) i * 0.07f);
        ggml_quantize_chunk(type, source.data(), weights->data, 0, 12, 256, nullptr);
        std::vector<uint8_t> original(ggml_nbytes(weights));
        memcpy(original.data(), weights->data, original.size());
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 2);
        ggml_set_f32(input, 1.0f);
        ggml_set_param(input);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
        int32_t routes[] = {1, 3, 3, 0};
        memcpy(ids->data, routes, sizeof(routes));
        auto * product = routed ? ggml_mul_mat_id(ctx, weights, input, ids) :
            ggml_mul_mat(ctx, ggml_view_2d(ctx, weights, 256, 3, weights->nb[1], 0), ggml_reshape_2d(ctx, input, 256, 2));
        auto * loss = ggml_sum(ctx, product);
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS;
        auto * dx = ggml_graph_get_grad(graph, input);
        float row[256];
        for (int token = 0; token < 2; ++token) {
            std::vector<float> expected(256, 0.0f);
            for (int route = 0; route < (routed ? 2 : 1); ++route) {
                for (int channel = 0; channel < 3; ++channel) {
                    const char * data = (const char *) weights->data + (routed ? routes[token*2+route] : 0)*weights->nb[2] + channel*weights->nb[1];
                    if (type == GGML_TYPE_F32) memcpy(row, data, sizeof(row));
                    else ggml_get_type_traits(type)->to_float(data, row, 256);
                    for (int j = 0; j < 256; ++j) expected[j] += row[j];
                }
            }
            for (int j = 0; j < 256; ++j) ok &= fabsf(((float *) dx->data)[token*256+j] - expected[j]) < 1e-5f;
        }
        ok &= memcmp(original.data(), weights->data, original.size()) == 0;
        ok &= ggml_graph_get_grad(graph, weights) == nullptr;
        ++total;
        pass += ok;
        fprintf(stdout, "frozen %s gradients %s: %s\n", routed ? "expert" : "matrix", ggml_type_name(type), ok ? "OK" : "FAIL");
        ggml_free(ctx);
      }
    }
    return {pass, total};
}

static std::pair<int, int> test_sparse_loss() {
    int pass = 0, total = 0;
    for (int mode = 0; mode < 3; ++mode) {
        auto * ctx = ggml_init({4*1024*1024, nullptr, false});
        auto * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5, 3);
        auto * labels = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
        float values[] = {0.2f, -0.7f, 1.1f, 0.4f, -0.2f, 9, -4, 3, 6, 8, -0.1f, 0.5f, 0.3f, -0.4f, 0.2f};
        int32_t ids[] = {2, -1, 0};
        if (mode == 1) std::fill(ids, ids+3, -1);
        if (mode == 2) for (float & value : values) value = 10000.0f;
        memcpy(logits->data, values, sizeof(values));
        memcpy(labels->data, ids, sizeof(ids));
        ggml_set_param(logits);
        auto * loss = ggml_cross_entropy_loss_sparse(ctx, logits, labels);
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 3) == GGML_STATUS_SUCCESS;
        auto * dx = ggml_graph_get_grad(graph, logits);
        float gradient[15]; memcpy(gradient, dx->data, sizeof(gradient));
        const float original_loss = *(float *) loss->data;
        if (mode == 1) ok &= original_loss == 0;
        if (mode == 2) ok &= fabsf(original_loss - logf(5.0f)) < 1e-6f;
        for (int i = 0; i < 15; ++i) {
            if (ids[i/5] == -1) ok &= gradient[i] == 0;
            const float eps = mode == 2 ? 0.125f : 0.01f;
            ((float *) logits->data)[i] = values[i]+eps;
            ggml_graph_compute_with_ctx(ctx, graph, 3);
            const float plus = *(float *) loss->data;
            ((float *) logits->data)[i] = values[i]-eps;
            ggml_graph_compute_with_ctx(ctx, graph, 3);
            const float minus = *(float *) loss->data;
            ((float *) logits->data)[i] = values[i];
            ok &= fabsf((plus-minus)/(2*eps) - gradient[i]) < 3e-4f;
        }
        if (mode == 0) {
            for (int i = 0; i < 15; ++i) ((float *) logits->data)[i] -= 0.1f*gradient[i];
            ggml_graph_compute_with_ctx(ctx, graph, 3);
            ok &= *(float *) loss->data < original_loss;
        }
        ++total; pass += ok;
        fprintf(stdout, "sparse masked loss mode %d: %s\n", mode, ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    return {pass, total};
}

static std::pair<int, int> test_gdn_parallel_gradients() {
    int pass = 0, total = 0;
    auto check = [&](bool ok, const char * name) {
        ++total; pass += ok;
        fprintf(stdout, "DeltaNet grouped backward %s: %s\n", name, ok ? "OK" : "FAIL");
    };
    for (const auto shape : {std::array<int, 3>{4, 4, 8}, {2, 4, 8}, {2, 3, 6}, {1, 2, 4}}) {
        for (bool vector_gate : {false, true}) for (bool strided : {false, true}) {
            constexpr int width = 4, tokens = 5, seqs = 2, snapshots = 2;
            std::vector<float> reference;
            size_t serial_scratch = 0;
            for (int limit : {1, 2, 4, 16}) {
                auto * ctx = ggml_init({16*1024*1024, nullptr, false});
                ggml_tensor * owners[6], * inputs[6];
                for (int input = 0; input < 6; ++input) {
                    const int heads = input == 0 ? shape[0] : input == 1 ? shape[1] : shape[2];
                    const int sequences = input == 0 ? 1 : seqs; // Q broadcasts across sequences; K does not.
                    const int columns = input == 3 ? (vector_gate ? width : 1) : input == 4 ? 1 : width;
                    if (input == 5) owners[input] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, width, heads, sequences);
                    else if (strided && input < 3) owners[input] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, columns, tokens, heads, sequences);
                    else owners[input] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, columns, heads, tokens, sequences);
                    inputs[input] = strided && input < 3 ? ggml_permute(ctx, owners[input], 0, 2, 1, 3) : owners[input];
                    ggml_set_param(owners[input]);
                    for (int64_t i = 0; i < ggml_nelements(owners[input]); ++i) {
                        const float variation = 0.03f*(float) ((i*7 + input*3) % 11);
                        ((float *) owners[input]->data)[i] = input == 3 ? -0.6f-variation : input == 4 ? 0.2f+variation : variation-0.12f;
                    }
                }
                auto * output = ggml_gated_delta_net(ctx, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], snapshots);
                ggml_gated_delta_net_set_backward_threads(output, limit);
                auto * loss = ggml_sum(ctx, ggml_sqr(ctx, output));
                ggml_set_loss(loss);
                auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
                ggml_build_forward_expand(graph, loss);
                ggml_build_backward_expand(ctx, graph, nullptr);
                auto * scratch = ggml_get_tensor(ctx, "gdn.backward_scratch");
                bool ok = scratch != nullptr;
                if (limit == 1) serial_scratch = ggml_nbytes(scratch);
                int groups = shape[0], divisor = shape[1];
                while (divisor) { const int next = groups % divisor; groups = divisor; divisor = next; }
                check(ok && ggml_nbytes(scratch) == serial_scratch*(size_t) std::min(limit, groups),
                    "planned scratch scales only with independent bounded workers");
                for (int workers : {1, 2, 7}) for (int repeat = 0; repeat < 3; ++repeat) {
                    ggml_graph_reset(graph);
                    std::fill_n((float *) scratch->data, ggml_nelements(scratch), NAN);
                    for (auto * owner : owners) {
                        auto * gradient = ggml_graph_get_grad(graph, owner);
                        std::fill_n((float *) gradient->data, ggml_nelements(gradient), NAN);
                    }
                    ok &= ggml_graph_compute_with_ctx(ctx, graph, workers) == GGML_STATUS_SUCCESS;
                    std::vector<float> actual;
                    for (auto * owner : owners) {
                        auto * gradient = ggml_graph_get_grad(graph, owner);
                        // A permuted owner's gradient can itself be a strided view.
                        for (int64_t element = 0; element < ggml_nelements(gradient); ++element) {
                            int64_t remaining = element;
                            size_t byte_offset = 0;
                            for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                                byte_offset += (remaining % gradient->ne[axis])*gradient->nb[axis];
                                remaining /= gradient->ne[axis];
                            }
                            actual.push_back(*(const float *) ((const char *) gradient->data + byte_offset));
                        }
                    }
                    ok &= std::all_of(actual.begin(), actual.end(), [](float value) { return std::isfinite(value); });
                    if (limit == 1 && workers == 1 && repeat == 0) reference = actual;
                    ok &= actual.size() == reference.size() &&
                        memcmp(actual.data(), reference.data(), actual.size()*sizeof(float)) == 0;
                }
                check(ok, "all derivatives match serial bytes across worker counts, poisoned buffers and repeats");
                if (limit == 1) {
                    // Independent double forward recurrence checks selected derivatives
                    // from all six inputs, including shared Q/K and initial/final state.
                    auto reference_loss = [&](int changed, int64_t element, double perturbation) {
                        auto value = [&](int input, int x, int y, int z, int w) {
                            const auto * t = inputs[input];
                            const auto * address = (const float *) ((const char *) t->data+x*t->nb[0]+y*t->nb[1]+z*t->nb[2]+w*t->nb[3]);
                            const int64_t index = address-(const float *) owners[input]->data;
                            return (double) *address + (input == changed && index == element ? perturbation : 0.0);
                        };
                        double sum = 0;
                        for (int seq = 0; seq < seqs; ++seq) for (int head = 0; head < shape[2]; ++head) {
                            std::vector<double> state(width*width);
                            for (int j = 0; j < width; ++j) for (int i = 0; i < width; ++i) state[j*width+i] = value(5, i, j, head, seq);
                            for (int t = 0; t < tokens; ++t) for (int j = 0; j < width; ++j) {
                                double prediction = 0;
                                for (int i = 0; i < width; ++i) {
                                    state[j*width+i] *= exp(value(3, vector_gate ? i : 0, head, t, seq));
                                    prediction += state[j*width+i]*value(1, i, head%shape[1], t, seq);
                                }
                                const double delta = value(4, 0, head, t, seq)*(value(2, j, head, t, seq)-prediction);
                                double attention = 0;
                                for (int i = 0; i < width; ++i) {
                                    state[j*width+i] += delta*value(1, i, head%shape[1], t, seq);
                                    attention += state[j*width+i]*value(0, i, head%shape[0], t, 0)/sqrt((double) width);
                                    if (t >= tokens-snapshots) sum += state[j*width+i]*state[j*width+i];
                                }
                                sum += attention*attention;
                            }
                        }
                        return sum;
                    };
                    size_t offset = 0;
                    const double expected_loss = reference_loss(-1, 0, 0);
                    bool numeric = fabs(expected_loss-*(float *) loss->data) < 2e-6;
                    if (!numeric) fprintf(stdout, "DeltaNet forward mismatch q=%d k=%d v=%d vector=%d strided=%d double=%.12g float=%.12g\n",
                        shape[0], shape[1], shape[2], vector_gate, strided, expected_loss, *(float *) loss->data);
                    for (int input = 0; input < 6; ++input) {
                        const int64_t count = ggml_nelements(owners[input]);
                        for (int64_t index : {int64_t(0), count/2, count-1}) {
                            const double difference = (reference_loss(input, index, 1e-4)-reference_loss(input, index, -1e-4))/2e-4;
                            const bool matched = fabs(difference-reference[offset+index]) < 2e-5*(1.0+fabs(difference));
                            if (!matched) fprintf(stdout, "DeltaNet derivative mismatch q=%d k=%d v=%d vector=%d strided=%d input=%d index=%lld double=%.12g float=%.12g\n",
                                shape[0], shape[1], shape[2], vector_gate, strided, input, (long long) index, difference, reference[offset+index]);
                            numeric &= matched;
                        }
                        offset += count;
                    }
                    check(numeric, "independent double finite differences cover grouped, broadcast and strided inputs");
                }
                ggml_free(ctx);
            }
        }
    }
    return {pass, total};
}

static std::pair<int, int> test_routing_gradients() {
    int pass = 0, total = 0;
    for (const auto bounds : {std::pair<float, float>{-1.0f, 1.0f}, {-INFINITY, 1.0f}, {-1.0f, INFINITY}}) {
        auto * ctx = ggml_init({1024*1024, nullptr, false});
        auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
        const float values[] = {-2, -1, -0.5f, 0, 0.5f, 1, 2};
        memcpy(input->data, values, sizeof(values));
        ggml_set_param(input);
        auto * loss = ggml_sum(ctx, ggml_clamp(ctx, input, bounds.first, bounds.second));
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS;
        const auto * dx = (const float *) ggml_graph_get_grad(graph, input)->data;
        for (int i = 0; i < 7; ++i) ok &= dx[i] == (values[i] > bounds.first && values[i] < bounds.second ? 1.0f : 0.0f);
        ++total; pass += ok;
        fprintf(stdout, "clamp gradients [%g,%g]: %s\n", bounds.first, bounds.second, ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    {
        auto * ctx = ggml_init({4*1024*1024, nullptr, false});
        auto * owner = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 7, 2, 2);
        for (int64_t i = 0; i < ggml_nelements(owner); ++i) ((float *) owner->data)[i] = sinf((float) i);
        ggml_set_param(owner);
        auto * input = ggml_view_4d(ctx, owner, 3, 5, 2, 2, owner->nb[1], owner->nb[2], owner->nb[3], owner->nb[0] + owner->nb[1]);
        auto * ids_owner = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 6, 2, 2);
        auto * ids = ggml_view_3d(ctx, ids_owner, 4, 2, 2, ids_owner->nb[1], ids_owner->nb[2], sizeof(int32_t));
        const int32_t selected[] = {0, 2, 2, 4};
        for (int batch = 0; batch < 4; ++batch) {
            for (int j = 0; j < 4; ++j) ((int32_t *) ids_owner->data)[batch*6 + j + 1] = (selected[j] + batch) % 5;
        }
        auto * loss = ggml_sum(ctx, ggml_sqr(ctx, ggml_get_rows(ctx, input, ids)));
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS;
        auto * dx = ggml_graph_get_grad(graph, owner);
        std::vector<float> reference(ggml_nelements(owner), 0.0f);
        for (int batch = 0; batch < 4; ++batch) for (int j = 0; j < 4; ++j) for (int x = 0; x < 3; ++x) {
            const int index = batch*28 + ((selected[j] + batch) % 5 + 1)*4 + x + 1;
            reference[index] += 2.0f*((float *) owner->data)[index];
        }
        for (size_t i = 0; i < reference.size(); ++i) ok &= reference[i] == ((float *) dx->data)[i];
        ok &= ggml_graph_compute_with_ctx(ctx, graph, 4) == GGML_STATUS_SUCCESS;
        for (size_t i = 0; i < reference.size(); ++i) ok &= reference[i] == ((float *) dx->data)[i];
        ok &= ggml_graph_get_grad(graph, ids_owner) == nullptr;
        ++total; pass += ok;
        fprintf(stdout, "batched gather gradients with strided views and duplicate indices: %s\n", ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    {
        auto * ctx = ggml_init({8*1024*1024, nullptr, false});
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
        auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 4);
        auto * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        auto * up = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 6, 4);
        auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 6, 4);
        auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 6, 4, 4);
        int offset = 0;
        for (auto * tensor : {input, a, b, up, gate, down}) {
            for (int64_t i = 0; i < ggml_nelements(tensor); ++i) ((float *) tensor->data)[i] = 0.5f*sinf((float) (++offset)*0.37f);
        }
        for (int64_t i = 0; i < ggml_nelements(input); ++i) ((float *) input->data)[i] += 0.75f;
        for (int i = 0; i < 16; ++i) ((float *) router->data)[i] = 0.2f*(i/4 - 1) + 0.03f*(i%4);
        ggml_set_param(a);
        ggml_set_param(b);
        std::vector<std::vector<uint8_t>> frozen;
        for (auto * tensor : {router, up, gate, down}) {
            frozen.emplace_back(ggml_nbytes(tensor));
            memcpy(frozen.back().data(), tensor->data, frozen.back().size());
        }
        auto * adapted = ggml_add(ctx, input, ggml_mul_mat(ctx, b, ggml_mul_mat(ctx, a, input)));
        auto * logits = ggml_mul_mat(ctx, router, adapted);
        auto * probabilities = ggml_soft_max(ctx, logits);
        auto * ids = ggml_argsort_top_k(ctx, probabilities, 2);
        auto * selected = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probabilities, 1, 4, 3), ids);
        selected = ggml_reshape_2d(ctx, selected, 2, 3);
        auto * denominator = ggml_clamp(ctx, ggml_sum_rows(ctx, selected), 6.103515625e-5f, INFINITY);
        auto * weights = ggml_reshape_3d(ctx, ggml_div(ctx, selected, denominator), 1, 2, 3);
        auto * x = ggml_reshape_3d(ctx, adapted, 4, 1, 3);
        auto * hidden = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate, x, ids), ggml_mul_mat_id(ctx, up, x, ids));
        auto * experts = ggml_mul(ctx, ggml_mul_mat_id(ctx, down, hidden, ids), weights);
        auto * output = ggml_add(ctx,
            ggml_view_2d(ctx, experts, 4, 3, experts->nb[2], 0),
            ggml_view_2d(ctx, experts, 4, 3, experts->nb[2], experts->nb[1]));
        auto * loss = ggml_sum(ctx, ggml_sqr(ctx, output));
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 3) == GGML_STATUS_SUCCESS;
        float router_gradient = 0;
        auto * dlogits = ggml_graph_get_grad(graph, logits);
        for (int64_t i = 0; i < ggml_nelements(dlogits); ++i) router_gradient += fabsf(((float *) dlogits->data)[i]);
        ok &= router_gradient > 1e-5f;
        if (router_gradient <= 1e-5f) fprintf(stderr, "routing gradient too small: %g\n", router_gradient);
        std::vector<std::vector<float>> gradients;
        for (auto * param : {a, b}) {
            gradients.emplace_back(ggml_nelements(param));
            memcpy(gradients.back().data(), ggml_graph_get_grad(graph, param)->data, ggml_nbytes(param));
        }
        // Independent double-precision evaluation avoids cancellation in F32 finite differences.
        auto reference_loss = [&](ggml_tensor * parameter, int64_t element, double perturbation) {
            auto value = [&](ggml_tensor * t, int64_t i) {
                return (double) ((float *) t->data)[i] + (t == parameter && i == element ? perturbation : 0.0);
            };
            double result = 0;
            for (int token = 0; token < 3; ++token) {
                double low_rank[2] = {}, adapted_ref[4] = {}, probabilities_ref[4] = {};
                for (int r = 0; r < 2; ++r) for (int c = 0; c < 4; ++c) low_rank[r] += value(a, r*4+c)*value(input, token*4+c);
                for (int c = 0; c < 4; ++c) {
                    adapted_ref[c] = value(input, token*4+c);
                    for (int r = 0; r < 2; ++r) adapted_ref[c] += value(b, c*2+r)*low_rank[r];
                }
                double sum = 0;
                for (int e = 0; e < 4; ++e) {
                    double score = 0;
                    for (int c = 0; c < 4; ++c) score += value(router, e*4+c)*adapted_ref[c];
                    probabilities_ref[e] = exp(score);
                    sum += probabilities_ref[e];
                }
                for (double & p : probabilities_ref) p /= sum;
                int routes[] = {0, 1, 2, 3};
                std::sort(routes, routes+4, [&](int l, int r) { return probabilities_ref[l] > probabilities_ref[r]; });
                const double normalizer = std::max(probabilities_ref[routes[0]] + probabilities_ref[routes[1]], 6.103515625e-5);
                double output_ref[4] = {};
                for (int j = 0; j < 2; ++j) {
                    const int e = routes[j];
                    for (int f = 0; f < 6; ++f) {
                        double up_ref = 0, gate_ref = 0;
                        for (int c = 0; c < 4; ++c) {
                            up_ref += value(up, e*24+f*4+c)*adapted_ref[c];
                            gate_ref += value(gate, e*24+f*4+c)*adapted_ref[c];
                        }
                        const double hidden_ref = up_ref*gate_ref/(1.0+exp(-gate_ref));
                        for (int c = 0; c < 4; ++c) output_ref[c] += value(down, e*24+c*6+f)*hidden_ref*probabilities_ref[e]/normalizer;
                    }
                }
                for (double v : output_ref) result += v*v;
            }
            return result;
        };
        ok &= fabs(reference_loss(nullptr, 0, 0) - *(float *) loss->data) < 1e-6;
        int parameter = 0;
        for (auto * param : {a, b}) {
            for (int64_t i = 0; i < ggml_nelements(param); ++i) {
                const double eps = 1e-4;
                const double numerical = (reference_loss(param, i, eps) - reference_loss(param, i, -eps))/(2*eps);
                const float analytical = gradients[parameter][i];
                if (fabs(numerical - analytical) >= 1e-6) {
                    fprintf(stderr, "routing derivative parameter=%d element=%zu: numerical=%g analytical=%g\n", parameter, (size_t) i, numerical, analytical);
                    ok = false;
                }
            }
            ++parameter;
        }
        int tensor_index = 0;
        for (auto * tensor : {router, up, gate, down}) {
            ok &= ggml_graph_get_grad(graph, tensor) == nullptr;
            ok &= memcmp(frozen[tensor_index].data(), tensor->data, ggml_nbytes(tensor)) == 0;
            ++tensor_index;
        }
        ok &= ggml_graph_get_grad(graph, ids) == nullptr;
        ++total; pass += ok;
        fprintf(stdout, "adapter gradients through frozen experts and normalized routing probabilities: %s\n", ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    return {pass, total};
}

static std::pair<int, int> test_attention_training() {
    int pass = 0, total = 0;
    for (int32_t n_past : {-1, 0, 2}) {
        auto * ctx = ggml_init({8*1024*1024, nullptr, false});
        auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 3, 4, 2);
        auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 5, 2, 2);
        auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 5, 2, 2);
        for (auto * input : {q, k, v}) {
            for (int64_t i = 0; i < ggml_nelements(input); ++i) ((float *) input->data)[i] = sinf((float) i + input->ne[0]);
            ggml_set_param(input);
        }
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5, 3);
        for (int query = 0; query < 3; ++query) {
            for (int key = 0; key < 5; ++key) ((float *) mask->data)[query*5 + key] = n_past < 0 || key <= query + n_past ? 0.0f : -INFINITY;
        }
        auto expand_heads = [&](ggml_tensor * input) {
            auto * grouped = ggml_reshape_4d(ctx, input, input->ne[0], input->ne[1], 1, input->ne[2]*input->ne[3]);
            auto * repeated = ggml_repeat_4d(ctx, grouped, input->ne[0], input->ne[1], q->ne[2]/input->ne[2], grouped->ne[3]);
            return ggml_reshape_4d(ctx, repeated, input->ne[0], input->ne[1], q->ne[2], q->ne[3]);
        };
        auto * scores = ggml_mul_mat(ctx, expand_heads(k), q);
        auto * probabilities = ggml_soft_max_ext(ctx, scores, mask, 0.5f, 0.0f);
        auto * dense = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, expand_heads(v))), probabilities);
        dense = ggml_cont(ctx, ggml_permute(ctx, dense, 0, 2, 1, 3));
        auto * bounded = ggml_attention_training(ctx, q, k, v, 0.5f, n_past);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, dense);
        ggml_build_forward_expand(graph, bounded);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS;
        std::vector<float> single(ggml_nelements(bounded));
        memcpy(single.data(), bounded->data, ggml_nbytes(bounded));
        for (size_t i = 0; i < single.size(); ++i) ok &= fabsf(single[i] - ((float *) dense->data)[i]) < 1e-6f;
        ok &= ggml_graph_compute_with_ctx(ctx, graph, 3) == GGML_STATUS_SUCCESS;
        ok &= memcmp(single.data(), bounded->data, ggml_nbytes(bounded)) == 0;
        auto backward = [&](ggml_tensor * output) {
            auto * loss = ggml_sum(ctx, ggml_sqr(ctx, output));
            ggml_set_loss(loss);
            auto * back = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
            ggml_build_forward_expand(back, loss);
            ggml_build_backward_expand(ctx, back, nullptr);
            ggml_graph_reset(back);
            ok &= ggml_graph_compute_with_ctx(ctx, back, 3) == GGML_STATUS_SUCCESS;
            return back;
        };
        auto * dense_back = backward(dense);
        auto * bounded_back = backward(bounded);
        for (auto * input : {q, k, v}) {
            const auto * reference = (const float *) ggml_graph_get_grad(dense_back, input)->data;
            const auto * actual = (const float *) ggml_graph_get_grad(bounded_back, input)->data;
            for (int64_t i = 0; i < ggml_nelements(input); ++i) ok &= fabsf(reference[i] - actual[i]) < 2e-6f;
        }
        ++total; pass += ok;
        fprintf(stdout, "training attention dense reference n_past=%d: %s\n", n_past, ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    {
        // A dense two-head score tensor alone needs 32 MiB at this sequence length.
        const int64_t tokens = 2048;
        auto * ctx = ggml_init({8*1024*1024, nullptr, false});
        auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, tokens, 2, 1);
        auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, tokens, 1, 1);
        auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, tokens, 1, 1);
        for (auto * input : {q, k, v}) {
            ggml_set_f32(input, 0.25f);
            ggml_set_param(input);
        }
        auto * output = ggml_attention_training(ctx, q, k, v, 0.5f, 0);
        auto * loss = ggml_sum(ctx, output);
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 3) == GGML_STATUS_SUCCESS;
        ok &= *(float *) loss->data == (float) (tokens*2*3)*0.25f;
        const auto * dv = (const float *) ggml_graph_get_grad(graph, v)->data;
        double first = 0.0;
        for (int64_t i = 1; i <= tokens; ++i) first += 2.0/i;
        ok &= fabs(dv[0] - first) < 1e-4;
        ok &= fabsf(dv[3*(tokens - 1)] - 2.0f/tokens) < 1e-6f;
        for (auto * input : {q, k}) {
            const auto * gradient = (const float *) ggml_graph_get_grad(graph, input)->data;
            for (int64_t i = 0; i < ggml_nelements(input); ++i) ok &= fabsf(gradient[i]) < 1e-6f;
        }
        ++total; pass += ok;
        fprintf(stdout, "training attention 2048 tokens with 8 MiB arena: %s\n", ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    return {pass, total};
}

static std::pair<int, int> test_l2_norm_gradients() {
    int pass = 0;
    for (bool clamped : {false, true}) {
        auto * ctx = ggml_init({1024*1024, nullptr, false});
        auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        ((float *) input->data)[0] = clamped ? 0.0f : 3.0f;
        ((float *) input->data)[1] = clamped ? 0.0f : 4.0f;
        ggml_set_param(input);
        auto * loss = ggml_sum(ctx, ggml_l2_norm(ctx, input, 0.1f));
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS;
        const auto * derivative = (const float *) ggml_graph_get_grad(graph, input)->data;
        ok &= fabsf(derivative[0] - (clamped ? 10.0f : 0.032f)) < 1e-6f;
        ok &= fabsf(derivative[1] - (clamped ? 10.0f : -0.024f)) < 1e-6f;
        pass += ok;
        fprintf(stdout, "L2 gradient clamped=%d: %s\n", clamped, ok ? "OK" : "FAIL");
        ggml_free(ctx);
    }
    return {pass, 2};
}

static std::pair<int, int> test_concat_gradients() {
    int pass = 0;
    for (int axis = 0; axis < 4; ++axis) {
        auto * ctx = ggml_init({1024*1024, nullptr, false});
        int64_t shape[] = {2, 3, 2, 2};
        auto * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, shape);
        shape[axis] += 1;
        auto * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, shape);
        for (auto * p : {a, b}) {
            ggml_set_param(p);
            for (int64_t i = 0; i < ggml_nelements(p); ++i) ((float *) p->data)[i] = sinf(i*0.17f);
        }
        auto * joined = ggml_cont(ctx, ggml_transpose(ctx, ggml_concat(ctx, a, b, axis)));
        auto * loss = ggml_add(ctx, ggml_sum(ctx, ggml_sqr(ctx, joined)), ggml_sum(ctx, a));
        ggml_set_loss(loss);
        auto * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(graph, loss);
        ggml_build_backward_expand(ctx, graph, nullptr);
        ggml_graph_reset(graph);
        bool ok = ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS;
        for (auto * p : {a, b}) {
            auto * gradient = ggml_graph_get_grad(graph, p);
            for (int64_t i = 0; i < ggml_nelements(p); ++i) ok &= fabsf(((float *) gradient->data)[i] -
                (2*((float *) p->data)[i] + (p == a ? 1 : 0))) < 1e-6f;
        }
        fprintf(stdout, "concat gradient axis %d with strided incoming gradient: %s\n", axis, ok ? "OK" : "FAIL");
        pass += ok;
        ggml_free(ctx);
    }
    return {pass, 4};
}

// Scoped failure at the real CPU buffer boundary; production training has no test hook.
// The harness creates graphs sequentially while this override is installed.
struct cpu_buffer_failure {
    using allocator = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t);
    static inline cpu_buffer_failure * active = nullptr;
    allocator original;
    std::atomic<uint32_t> calls{0};
    uint32_t fail_at;
    uint32_t failures = 0;
    bool poison;
    explicit cpu_buffer_failure(uint32_t fail_at, bool poison = false) :
            original(ggml_backend_cpu_buffer_type()->iface.alloc_buffer), fail_at(fail_at), poison(poison) {
        GGML_ASSERT(!active);
        active = this;
        ggml_backend_cpu_buffer_type()->iface.alloc_buffer = allocate;
    }
    ~cpu_buffer_failure() {
        ggml_backend_cpu_buffer_type()->iface.alloc_buffer = original;
        active = nullptr;
    }
    static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size) {
        auto & fault = *active;
        if (++fault.calls == fault.fail_at) { ++fault.failures; return nullptr; }
        auto * buffer = fault.original(type, size);
        if (buffer && fault.poison) ggml_backend_buffer_clear(buffer, 0xff);
        return buffer;
    }
};

static std::pair<int, int> test_graph_allocator_metadata() {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * label) {
        ++total; pass += value;
        fprintf(stdout, "Graph allocator metadata %s: %s\n", label, value ? "OK" : "FAIL");
    };
    auto make_graph = [](ggml_context * ctx, int nodes) {
        auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        ggml_set_input(input);
        auto * output = input;
        for (int i = 0; i < nodes; ++i) output = ggml_scale(ctx, output, 0.5f);
        ggml_set_output(output);
        auto * graph = ggml_new_graph_custom(ctx, 128, false);
        ggml_build_forward_expand(graph, output);
        return graph;
    };
    auto * large_ctx = ggml_init({1024*1024, nullptr, true});
    auto * small_ctx = ggml_init({1024*1024, nullptr, true});
    auto * large = make_graph(large_ctx, 64);
    auto * small_graph = make_graph(small_ctx, 2);
    auto * planner = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    const size_t empty = ggml_gallocr_get_metadata_size(planner);
    size_t bytes = 0;
    ggml_gallocr_reserve_n_size(planner, large, nullptr, nullptr, &bytes);
    const size_t planned = ggml_gallocr_get_metadata_size(planner);
    check(ggml_gallocr_get_metadata_size(nullptr) == 0 && empty > 0 && planned > empty && bytes > 0 &&
        ggml_gallocr_get_buffer_size(planner, 0) == 0, "size-only reservation accounts for planner state without payload allocation");
    check(ggml_gallocr_reserve(planner, large) && ggml_gallocr_alloc_graph(planner, large) &&
        ggml_gallocr_get_buffer_size(planner, 0) == bytes && ggml_gallocr_get_metadata_size(planner) == planned,
        "allocated payload and metadata match their separate reservations");
    ggml_gallocr_reserve_n_size(planner, small_graph, nullptr, nullptr, &bytes);
    check(ggml_gallocr_get_metadata_size(planner) == planned, "smaller graph does not hide retained allocation-table capacity");
    ggml_backend_buffer_type_t duplicate[] = {ggml_backend_cpu_buffer_type(), ggml_backend_cpu_buffer_type()};
    auto * shared = ggml_gallocr_new_n(duplicate, 2);
    auto * single = ggml_gallocr_new(duplicate[0]);
    size_t sizes[2];
    ggml_gallocr_reserve_n_size(shared, small_graph, nullptr, nullptr, sizes);
    ggml_gallocr_reserve_n_size(single, small_graph, nullptr, nullptr, &bytes);
    check(ggml_gallocr_get_metadata_size(shared) == ggml_gallocr_get_metadata_size(single) + 3*sizeof(void *),
        "shared buffer type is charged once apart from descriptor-array slots");
    ggml_gallocr_free(shared);
    ggml_gallocr_free(single);
    ggml_gallocr_free(planner);
    ggml_free(large_ctx);
    ggml_free(small_ctx);
    return {pass, total};
}

// Exercise graph rebuilds with multiple independent Q/K groups. All other Qwen
// fixtures retain their original one-group dimensions.
static std::pair<int, int> test_qwen_recurrent_retry(llama_model * model, llama_adapter_lora * adapter,
        llama_adapter_training_params config) {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * label) {
        ++total; pass += value;
        fprintf(stdout, "Qwen recurrent CPU retry %s: %s\n", label, value ? "OK" : "FAIL");
        return value;
    };
    auto parameters = [&]() {
        std::vector<float> values;
        for (const auto & entry : adapter->ab_map) for (auto * parameter : {entry.second.a, entry.second.b}) {
            const auto * data = static_cast<const float *>(parameter->data);
            values.insert(values.end(), data, data + ggml_nelements(parameter));
        }
        return values;
    };
    const auto immutable = parameters();
    const llama_token tokens[] = {1, 3, 2, 4}, labels[] = {3, -1, 4, 5};
    auto evaluate = [&](llama_adapter_training * training, float & loss, std::vector<float> & gradients) {
        if (!training || !llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr)) return false;
        gradients.clear();
        for (const auto & entry : adapter->ab_map) for (auto * parameter : {entry.second.a, entry.second.b}) {
            const size_t offset = gradients.size(), count = ggml_nelements(parameter);
            gradients.resize(offset + count);
            if (llama_adapter_training_gradient(training, parameter->name, gradients.data() + offset, count) != count) return false;
        }
        return std::isfinite(loss) && parameters() == immutable;
    };
    for (bool reuse : {false, true}) for (bool checkpointed : {false, true}) {
        config.reuse_graph_buffers = reuse;
        char error[256];
        auto initialize = [&](llama_adapter_training_params selected) {
            return checkpointed ? llama_adapter_training_init_checkpointed(model, adapter, selected, nullptr, error, sizeof(error)) :
                llama_adapter_training_init(model, adapter, selected, error, sizeof(error));
        };
        auto * reference = initialize(config);
        float expected = NAN;
        std::vector<float> expected_gradients;
        if (!check(evaluate(reference, expected, expected_gradients), "complete reference gradients")) {
            llama_adapter_training_free(reference);
            continue;
        }
        auto tight = config;
        tight.workspace_budget_bytes = llama_adapter_training_workspace_size(reference) - 1;
        auto * bounded = initialize(tight);
        float actual = NAN;
        std::vector<float> gradients;
        check(bounded && llama_adapter_training_workspace_size(bounded) <= tight.workspace_budget_bytes,
                "strict CPU budget fits by reducing scratch concurrency");
        check(evaluate(bounded, actual, gradients) && actual == expected && gradients == expected_gradients,
                "budget retry preserves exact loss and every adapter derivative");
        llama_adapter_training_free(bounded);

        llama_adapter_training * recovered = nullptr;
        {
            // The first layer has full attention; the second is recurrent.
            // Its first allocation fails before any recurrence or optimizer work.
            cpu_buffer_failure fault(checkpointed ? 2 : 1);
            recovered = initialize(config);
            check(evaluate(recovered, actual, gradients) && fault.failures == 1 &&
                    actual == expected && gradients == expected_gradients,
                    "allocation refusal rebuilds the complete graph without partial gradients");
        }
        llama_adapter_training_free(recovered);
        auto impossible = config;
        impossible.workspace_budget_bytes = 1;
        auto * refused = initialize(impossible);
        check(!refused && strstr(error, "budget"), "impossible minimum fails without weakening its budget");
        llama_adapter_training_free(refused);
        check(parameters() == immutable, "all retries leave adapter parameters unchanged");
        llama_adapter_training_free(reference);
    }
    return {pass, total};
}

static std::pair<int, int> test_qwen_training() {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * label) {
        ++total; pass += value;
        fprintf(stdout, "Qwen training %s: %s\n", label, value ? "OK" : "FAIL");
    };
    const char * requested_backend = std::getenv("LLAMA_TEST_ACTIVATION_BACKEND");
    if (requested_backend) ggml_backend_load_all();
    ggml_backend_ptr activation_backend(ggml_backend_init_by_name(requested_backend ? requested_backend : "CPU", nullptr));
    check(activation_backend != nullptr, "requested activation backend is available");
    if (activation_backend) fprintf(stdout, "Qwen activation backend: %s\n", ggml_backend_name(activation_backend.get()));
    for (int variant : {0, 1, 2, 3, 4}) {
        const bool mixed = variant == 1;
        const bool grouped = variant == 4;
        const uint32_t state = grouped ? 64 : 8, rank = grouped ? 4 : 2, groups = grouped ? 2 : 1;
        const uint32_t inner = state*rank, qkv = 2*state*groups + inner;
        const int embd = mixed ? 256 : 32;
        const int ffn = variant == 3 ? 4096 : embd;
        const uint32_t vocab = variant == 2 ? 16384 : 8;
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * meta = gguf_init_empty();
        gguf_set_val_str(meta, "general.architecture", "qwen3next");
        gguf_set_val_str(meta, "tokenizer.ggml.model", "none");
        for (auto setting : {std::pair<const char *, uint32_t>{"vocab_size", vocab}, {"context_length", 64},
                {"embedding_length", (uint32_t) embd}, {"block_count", 3}, {"feed_forward_length", (uint32_t) ffn},
                {"expert_count", 4}, {"expert_used_count", 2}, {"expert_feed_forward_length", (uint32_t) ffn},
                {"expert_shared_feed_forward_length", (uint32_t) ffn}, {"attention.head_count", 2}, {"attention.head_count_kv", 1},
                {"attention.key_length", 16}, {"attention.value_length", 16}, {"rope.dimension_count", 16},
                {"ssm.conv_kernel", 4}, {"ssm.inner_size", inner}, {"ssm.state_size", state}, {"ssm.time_step_rank", rank}, {"ssm.group_count", groups}}) {
            gguf_set_val_u32(meta, (std::string("qwen3next.") + setting.first).c_str(), setting.second);
        }
        const bool recurrent[] = {false, true, false};
        gguf_set_arr_data(meta, "qwen3next.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent, 3);
        gguf_set_val_f32(meta, "qwen3next.attention.layer_norm_rms_epsilon", 1e-5f);
        auto tensor = [&](const std::string & name, int64_t x, int64_t y = 1, int64_t z = 1) {
            ggml_type type = GGML_TYPE_F32;
            if (mixed && x == 256 && y > 1) {
                const ggml_type formats[] = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_BF16};
                type = formats[gguf_get_n_tensors(meta) % 5];
            }
            auto * t = ggml_new_tensor_3d(ctx, type, x, y, z);
            ggml_set_name(t, name.c_str());
            gguf_add_tensor(meta, t);
        };
        tensor("token_embd.weight", embd, vocab);
        tensor("output.weight", embd, vocab);
        tensor("output_norm.weight", embd);
        std::vector<std::string> targets;
        for (int il = 0; il < 3; ++il) {
            const std::string prefix = "blk." + std::to_string(il) + ".";
            tensor(prefix + "attn_norm.weight", embd);
            tensor(prefix + "post_attention_norm.weight", embd);
            if (il == 1) {
                if (mixed) {
                    tensor(prefix + "ssm_in.weight", embd, qkv + inner);
                } else {
                    tensor(prefix + "attn_qkv.weight", embd, qkv);
                    tensor(prefix + "attn_gate.weight", embd, inner);
                }
                tensor(prefix + "ssm_conv1d.weight", 4, qkv);
                tensor(prefix + "ssm_dt.bias", rank);
                tensor(prefix + "ssm_a", rank);
                tensor(prefix + "ssm_ba.weight", embd, 2*rank);
                tensor(prefix + "ssm_norm.weight", state);
                tensor(prefix + "ssm_out.weight", inner, embd);
                targets.emplace_back(prefix + "ssm_out.weight");
            } else {
                tensor(prefix + "attn_q.weight", embd, 64);
                tensor(prefix + "attn_k.weight", embd, 16);
                tensor(prefix + "attn_v.weight", embd, 16);
                tensor(prefix + "attn_output.weight", 32, embd);
                tensor(prefix + "attn_q_norm.weight", 16);
                tensor(prefix + "attn_k_norm.weight", 16);
                targets.emplace_back(prefix + "attn_output.weight");
            }
            tensor(prefix + "ffn_gate_inp.weight", embd, 4);
            for (const char * name : {"ffn_up_exps.weight", "ffn_gate_exps.weight", "ffn_down_exps.weight"}) {
                const bool down = std::string(name) == "ffn_down_exps.weight";
                tensor(prefix + name, down ? ffn : embd, down ? embd : ffn, 4);
            }
            tensor(prefix + "ffn_gate_inp_shexp.weight", embd);
            for (const char * name : {"ffn_up_shexp.weight", "ffn_gate_shexp.weight", "ffn_down_shexp.weight"}) {
                const bool down = std::string(name) == "ffn_down_shexp.weight";
                tensor(prefix + name, down ? ffn : embd, down ? embd : ffn);
                targets.emplace_back(prefix + name);
            }
        }
        const size_t header = gguf_get_meta_size(meta);
        size_t size = header;
        for (int64_t i = 0; i < gguf_get_n_tensors(meta); ++i) size = std::max(size, header + gguf_get_tensor_offset(meta, i) + gguf_get_tensor_size(meta, i));
        std::vector<uint8_t> base(size);
        gguf_get_meta_data(meta, base.data());
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = t->name;
            const int64_t index = gguf_find_tensor(meta, t->name);
            std::vector<float> values(ggml_nelements(t));
            for (size_t i = 0; i < values.size(); ++i) values[i] = name.find("norm") != std::string::npos ? 1.0f :
                name.find("ssm_a") != std::string::npos ? -0.5f : (float) (sin(i*0.17 + index*0.63)*0.6/sqrt((double) t->ne[0]));
            ggml_quantize_chunk(t->type, values.data(), base.data()+header+gguf_get_tensor_offset(meta, index), 0, ggml_nrows(t), t->ne[0], nullptr);
        }
        gguf_free(meta);
        ggml_free(ctx);
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.use_extra_bufts = false;
        auto * model = llama_model_load_from_buffer_view(base.data(), base.size(), params);
        check(model != nullptr, mixed ? "mixed-format mapped fixture" : "F32 mapped fixture");
        if (!model) continue;
        const auto original = base;
        std::vector<const char *> names;
        for (const auto & name : targets) names.push_back(name.c_str());
        auto * adapter = llama_adapter_lora_init_training(model, names.data(), names.size(), 2, 4.0f, 20260920);
        check(adapter != nullptr, "initialize all target kinds");
        if (!adapter) { llama_model_free(model); continue; }
        for (const auto & entry : adapter->ab_map) {
            for (int64_t i = 0; i < ggml_nelements(entry.second.b); ++i) ((float *) entry.second.b->data)[i] = 0.01f*sinf((float) i);
        }
        llama_adapter_training_params config = {4, 2, 128*1024*1024};
        if (grouped) {
            const auto result = test_qwen_recurrent_retry(model, adapter, config);
            pass += result.first; total += result.second;
            check(base == original, "recurrent retries leave the mapped base unchanged");
            llama_adapter_lora_free(adapter); llama_model_free(model);
            continue;
        }
        char error[256];
        auto * training = llama_adapter_training_init(model, adapter, config, error, sizeof(error));
        check(training != nullptr, "build complete causal graph");
        if (!training) {
            fprintf(stderr, "training init: %s\n", error);
            llama_adapter_lora_free(adapter); llama_model_free(model); continue;
        }
        const size_t workspace = llama_adapter_training_workspace_size(training);
        check(workspace > 0 && workspace <= config.workspace_budget_bytes, "workspace accounting");
        auto too_small = config;
        too_small.n_threads = 1;
        auto * minimum = llama_adapter_training_init(model, adapter, too_small, error, sizeof(error));
        const size_t minimum_workspace = llama_adapter_training_workspace_size(minimum);
        check(minimum && minimum_workspace > 1, "measure minimum-concurrency CPU workspace");
        llama_adapter_training_free(minimum);
        too_small.workspace_budget_bytes = minimum_workspace > 1 ? minimum_workspace - 1 : 1;
        auto * rejected = llama_adapter_training_init(model, adapter, too_small, error, sizeof(error));
        check(rejected == nullptr && strstr(error, "budget"), "reject insufficient workspace");
        llama_adapter_training_free(rejected);
        const auto architecture = model->arch;
        model->arch = LLM_ARCH_LLAMA;
        rejected = llama_adapter_training_init(model, adapter, config, error, sizeof(error));
        model->arch = architecture;
        check(rejected == nullptr && strstr(error, "Qwen3Next"), "reject unsupported architecture");
        llama_adapter_training_free(rejected);
        const char * unsupported_target = "blk.0.ffn_gate_inp.weight";
        auto * unsupported = llama_adapter_lora_init_training(model, &unsupported_target, 1, 2, 4.0f, 0);
        rejected = llama_adapter_training_init(model, unsupported, config, error, sizeof(error));
        check(unsupported && !rejected && strstr(error, "target"), "reject unsupported adapter target");
        llama_adapter_training_free(rejected);
        llama_adapter_lora_free(unsupported);
        llama_token tokens[] = {1, 3, 2, 4}, labels[] = {3, -1, 4, 5};
        float loss = 0;
        check(llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr), "full forward and backward");
        if (*llama_adapter_training_error(training)) fprintf(stderr, "%s\n", llama_adapter_training_error(training));
        const float first_loss = loss;
        auto * first = adapter->ab_map.at(targets.front()).a;
        std::vector<float> gradient(ggml_nelements(first));
        check(llama_adapter_training_gradient(training, first->name, gradient.data(), gradient.size()) == gradient.size() &&
            std::any_of(gradient.begin(), gradient.end(), [](float g) { return fabsf(g) > 1e-7f; }), "gradient reaches adapter before recurrent layer");
        if (!mixed) {
            bool close = true;
            for (size_t i : {size_t(0), size_t(11), size_t(31), size_t(57)}) {
                const float value = ((float *) first->data)[i];
                const float eps = 0.01f;
                float plus = NAN, minus = NAN;
                ((float *) first->data)[i] = value + eps;
                close &= llama_adapter_training_compute(training, tokens, labels, &plus, nullptr, nullptr);
                ((float *) first->data)[i] = value - eps;
                close &= llama_adapter_training_compute(training, tokens, labels, &minus, nullptr, nullptr);
                ((float *) first->data)[i] = value;
                close &= std::isfinite(plus) && std::isfinite(minus) && fabsf((plus - minus)/(2*eps) - gradient[i]) < 3e-4f;
            }
            check(close, "full-graph finite differences");
        }
        auto inference_params = llama_context_default_params();
        inference_params.n_ctx = 64; inference_params.n_batch = 4; inference_params.n_ubatch = 4;
        inference_params.n_threads = 2; inference_params.n_threads_batch = 2;
        inference_params.offload_kqv = false; inference_params.op_offload = false;
        inference_params.type_k = GGML_TYPE_F32; inference_params.type_v = GGML_TYPE_F32;
        inference_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        auto inference_loss = [&](llama_adapter_lora * selected_adapter) {
            // Compare the same frozen-weight/F32-activation objective. Ordinary
            // inference may quantize activations; its extra rounding is not training.
            const auto original_precision = model->prec_policy.prec_src1;
            for (const auto & tensor : model->tensors_by_name) model->prec_policy.prec_src1[tensor.second] = GGML_PREC_F32;
            auto * inference = llama_init_from_model(model, inference_params);
            if (!inference) {
                model->prec_policy.prec_src1 = original_precision;
                return std::numeric_limits<double>::quiet_NaN();
            }
            float scale = 1;
            bool success = llama_set_adapters_lora(inference, &selected_adapter, 1, &scale) == 0;
            auto batch = llama_batch_init(4, 0, 1);
            batch.n_tokens = 4;
            for (int i = 0; i < 4; ++i) {
                batch.token[i] = tokens[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0; batch.logits[i] = 1;
            }
            success &= llama_decode(inference, batch) == 0;
            double expected_loss = 0;
            for (int i = 0; success && i < 4; ++i) if (labels[i] >= 0) {
                const float * logits = llama_get_logits_ith(inference, i);
                const float max = *std::max_element(logits, logits+vocab);
                double sum = 0;
                for (uint32_t j = 0; j < vocab; ++j) sum += exp((double) logits[j] - max);
                expected_loss += log(sum) + max - logits[labels[i]];
            }
            llama_batch_free(batch);
            llama_free(inference);
            model->prec_policy.prec_src1 = original_precision;
            return success ? expected_loss/3 : std::numeric_limits<double>::quiet_NaN();
        };
        check(fabs(inference_loss(adapter) - first_loss) < 2e-5, "loss matches inference with F32 activations and caches");
        check(!llama_adapter_training_compute(training, tokens, labels, &loss, [](void *) { return true; }, nullptr) &&
            llama_adapter_training_gradient(training, first->name, nullptr, 0) == 0, "cancellation invalidates gradients");
        check(llama_adapter_training_failure_code(training) == LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED, "cancelled compute is never retryable allocation failure");
        int abort_count = 0;
        check(!llama_adapter_training_compute(training, tokens, labels, &loss, [](void * count) { return ++*(int *) count >= 4; }, &abort_count) &&
            abort_count >= 4 && llama_adapter_training_gradient(training, first->name, nullptr, 0) == 0, "cancellation during graph execution");
        llama_token invalid_labels[] = {-1, -1, -1, -1};
        check(!llama_adapter_training_compute(training, tokens, invalid_labels, &loss, nullptr, nullptr), "reject entirely masked sequence");
        invalid_labels[0] = vocab;
        check(!llama_adapter_training_compute(training, tokens, invalid_labels, &loss, nullptr, nullptr), "reject invalid target token");
        check(llama_adapter_training_failure_code(training) == LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, "invalid label failure classification");
        check(llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr) && loss == first_loss, "repeat starts with fresh recurrent state");
        check(llama_adapter_training_failure_code(training) == LLAMA_ADAPTER_TRAINING_FAILURE_NONE, "successful compute resets previous failure classification");
        float guard = 123.0f;
        check(llama_adapter_training_gradient(training, first->name, &guard, 1) == gradient.size() && guard == 123.0f, "undersized gradient destination untouched");
        llama_adapter_training_failure failure = LLAMA_ADAPTER_TRAINING_FAILURE_INVALID;
        auto * recomputed = llama_adapter_training_init_checkpointed_ex(model, adapter, config, nullptr, &failure, error, sizeof(error));
        check(failure == LLAMA_ADAPTER_TRAINING_FAILURE_NONE && !*error, "successful initialization clears failure classification");
        auto impossible = config;
        impossible.workspace_budget_bytes = 1;
        auto * refused = llama_adapter_training_init_checkpointed_ex(model, adapter, impossible, nullptr, &failure, error, sizeof(error));
        check(!refused && failure == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED && *error,
            "insufficient workspace is a typed recoverable resource failure");
        llama_adapter_training_free(refused);
        impossible = config;
        impossible.n_tokens = 0;
        refused = llama_adapter_training_init_checkpointed_ex(model, adapter, impossible, nullptr, &failure, error, sizeof(error));
        check(!refused && failure == LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, "invalid configuration is not a resource failure");
        llama_adapter_training_free(refused);
        check(llama_adapter_training_failure_code(nullptr) == LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, "null context failure classification");
        check(recomputed != nullptr, "preflight layer recomputation");
        if (!recomputed) fprintf(stderr, "recomputation: %s\n", error);
        auto equivalent = [&](llama_adapter_training * candidate) {
            float candidate_loss = NAN;
            bool ok = candidate && llama_adapter_training_compute(candidate, tokens, labels, &candidate_loss, nullptr, nullptr);
            if (candidate && !ok) fprintf(stderr, "recomputed compute: %s\n", llama_adapter_training_error(candidate));
            ok &= fabsf(candidate_loss-first_loss) < 2e-6f;
            for (const auto & entry : adapter->ab_map) for (auto * p : {entry.second.a, entry.second.b}) {
                std::vector<float> reference(ggml_nelements(p)), actual(reference.size());
                ok &= llama_adapter_training_gradient(training, p->name, reference.data(), reference.size()) == reference.size();
                ok &= llama_adapter_training_gradient(candidate, p->name, actual.data(), actual.size()) == actual.size();
                for (size_t i = 0; i < reference.size(); ++i) ok &= fabsf(reference[i]-actual[i]) < 2e-5f;
            }
            return ok;
        };
        check(equivalent(recomputed), "recomputed loss and every adapter gradient match full graph");
        if (activation_backend) {
            auto delegated = config;
            delegated.activation_backend = activation_backend.get();
            delegated.activation_workspace_budget_bytes = 128*1024*1024;
            for (bool reuse : {false, true}) {
                delegated.reuse_graph_buffers = reuse;
                auto * offloaded = llama_adapter_training_init(model, adapter, delegated, error, sizeof(error));
                auto * offloaded_layers = llama_adapter_training_init_checkpointed(model, adapter, delegated, nullptr, error, sizeof(error));
                check(offloaded && offloaded_layers, "initialize activation-only complete and recomputed graphs");
                const size_t device_bytes = llama_adapter_training_activation_workspace_size(offloaded);
                const size_t layer_bytes = llama_adapter_training_activation_workspace_size(offloaded_layers);
                const size_t selected = llama_adapter_training_activation_operation_count(offloaded);
                check(selected > 0 && (!grouped || selected == 2) &&
                    selected == llama_adapter_training_activation_operation_count(offloaded_layers),
                    "activation delegation selects supported recurrent forward and backward nodes");
                check(layer_bytes > 0 && layer_bytes <= device_bytes && device_bytes <= delegated.activation_workspace_budget_bytes,
                    "activation device allocation is separately bounded across recomputed stages");
                check(llama_adapter_training_activation_buffer_peak_size(offloaded) > 0 &&
                    llama_adapter_training_activation_buffer_peak_size(offloaded) <= device_bytes &&
                    llama_adapter_training_activation_buffer_peak_size(offloaded_layers) == 0 &&
                    llama_adapter_training_activation_buffer_peak_size(nullptr) == 0,
                    "owned activation buffers are measured only after real allocation");

                auto device_equivalent = [&](llama_adapter_training * candidate) {
                    bool ok = equivalent(candidate);
                    double reference_energy = 0, difference_energy = 0, max_relative = 0;
                    size_t parameters = 0, mismatches = 0;
                    for (const auto & entry : adapter->ab_map) for (auto * p : {entry.second.a, entry.second.b}) {
                        std::vector<float> expected(ggml_nelements(p)), actual(expected.size());
                        ok &= llama_adapter_training_gradient(training, p->name, expected.data(), expected.size()) == expected.size();
                        ok &= llama_adapter_training_gradient(candidate, p->name, actual.data(), actual.size()) == actual.size();
                        double energy = 0, difference = 0;
                        for (size_t i = 0; i < expected.size(); ++i) {
                            ok &= std::isfinite(expected[i]) && std::isfinite(actual[i]);
                            const double delta = (double) actual[i] - expected[i];
                            energy += (double) expected[i]*expected[i];
                            difference += delta*delta;
                        }
                        const double relative = sqrt(difference)/std::max(sqrt(energy), 1e-20);
                        if (sqrt(difference) > 5e-4*sqrt(energy) + 1e-10) {
                            ++mismatches;
                            fprintf(stderr, "Activation gradient mismatch %s relative=%.12g\n", p->name, relative);
                        }
                        max_relative = std::max(max_relative, relative);
                        reference_energy += energy;
                        difference_energy += difference;
                        parameters += expected.size();
                    }
                    const double relative = sqrt(difference_energy)/std::max(sqrt(reference_energy), 1e-20);
                    fprintf(stdout, "Activation gradient agreement variant=%d reuse=%d parameters=%zu mismatches=%zu max_relative=%.12g global_relative=%.12g\n",
                            variant, (int) reuse, parameters, mismatches, max_relative, relative);
                    return ok && parameters > 0 && reference_energy > 0 && mismatches == 0 && relative <= 5e-5;
                };
                check(device_equivalent(offloaded) && device_equivalent(offloaded_layers), "activation-only compute preserves every adapter gradient");
                const size_t actual_peak = llama_adapter_training_activation_buffer_peak_size(offloaded_layers);
                check(actual_peak > 0 && actual_peak <= layer_bytes &&
                    actual_peak <= llama_adapter_training_activation_buffer_peak_size(offloaded),
                    "recomputed allocation peak fits the largest complete stage");

                check(device_equivalent(offloaded) && device_equivalent(offloaded_layers), "activation-only repeat refreshes all transferred inputs");
                check(llama_adapter_training_activation_buffer_peak_size(offloaded_layers) == actual_peak,
                    "repeated compute does not accumulate freed device buffer sizes");
                float eval_loss = NAN;
                check(offloaded && llama_adapter_training_evaluate(offloaded, tokens, labels, &eval_loss, nullptr, nullptr) &&
                    fabsf(eval_loss-first_loss) < 2e-6f && llama_adapter_training_gradient(offloaded, first->name, nullptr, 0) == 0,
                    "activation evaluation retains forward-only execution and invalidates gradients");
                int cancelled_after = 0;
                check(offloaded && !llama_adapter_training_compute(offloaded, tokens, labels, &loss, [](void * data) {
                    return ++*static_cast<int *>(data) >= 8;
                }, &cancelled_after) && cancelled_after >= 8 &&
                    llama_adapter_training_failure_code(offloaded) == LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED &&
                    llama_adapter_training_gradient(offloaded, first->name, nullptr, 0) == 0,
                    "activation cancellation exposes no partial gradients");
                check(device_equivalent(offloaded) && original == base, "activation cancellation recovery keeps mapped base immutable");
                const char * device_binding = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
                auto settings = llama_adapter_optimizer_default_params();
                auto * optimizer = llama_adapter_optimizer_init(adapter, settings, device_binding, error, sizeof(error));
                // Resume retains initialization provenance as well as parameter values.
                auto * clone = llama_adapter_lora_init_training(model, names.data(), names.size(), 2, 4.0f, 20260920);
                auto * resumed = clone ? llama_adapter_optimizer_init(clone, settings, device_binding, error, sizeof(error)) : nullptr;
                auto * resumed_training = clone ? llama_adapter_training_init_checkpointed(model, clone, delegated, nullptr, error, sizeof(error)) : nullptr;
                auto snapshot = [](llama_adapter_optimizer * selected_optimizer) {
                    std::vector<uint8_t> bytes(llama_adapter_optimizer_save(selected_optimizer, nullptr, 0));
                    if (bytes.empty() || llama_adapter_optimizer_save(selected_optimizer, bytes.data(), bytes.size()) != bytes.size()) bytes.clear();
                    return bytes;
                };
                const auto initial = snapshot(optimizer);
                bool resumed_ok = optimizer && resumed && resumed_training && offloaded_layers && !initial.empty();
                if (resumed_ok) {
                    float candidate_loss = NAN, resumed_loss = NAN;
                    resumed_ok &= llama_adapter_training_compute(offloaded_layers, tokens, labels, &candidate_loss, nullptr, nullptr);
                    resumed_ok &= llama_adapter_optimizer_accumulate(optimizer, offloaded_layers);
                    const auto pending = snapshot(optimizer);
                    resumed_ok &= !pending.empty() && llama_adapter_optimizer_pending_tokens(optimizer) == 3 &&
                            llama_adapter_optimizer_load(resumed, pending.data(), pending.size());
                    const llama_token next_tokens[] = {4, 2, 3, 1}, next_labels[] = {-1, -1, -1, 2};
                    for (int step = 0; step < 3 && resumed_ok; ++step) {
                        if (step) {
                            resumed_ok &= llama_adapter_training_compute(offloaded_layers, tokens, labels, &candidate_loss, nullptr, nullptr);
                            resumed_ok &= llama_adapter_optimizer_accumulate(optimizer, offloaded_layers);
                            resumed_ok &= llama_adapter_training_compute(resumed_training, tokens, labels, &resumed_loss, nullptr, nullptr);
                            resumed_ok &= llama_adapter_optimizer_accumulate(resumed, resumed_training);
                        }
                        resumed_ok &= llama_adapter_training_compute(offloaded_layers, next_tokens, next_labels, &candidate_loss, nullptr, nullptr);
                        resumed_ok &= llama_adapter_optimizer_accumulate(optimizer, offloaded_layers);
                        resumed_ok &= llama_adapter_training_compute(resumed_training, next_tokens, next_labels, &resumed_loss, nullptr, nullptr);
                        resumed_ok &= llama_adapter_optimizer_accumulate(resumed, resumed_training);
                        const auto accumulated = snapshot(optimizer);
                        resumed_ok &= !accumulated.empty() && accumulated == snapshot(resumed) &&
                                llama_adapter_optimizer_pending_tokens(optimizer) == 4 && candidate_loss == resumed_loss;
                        resumed_ok &= llama_adapter_optimizer_step(optimizer, 0.0001f) && llama_adapter_optimizer_step(resumed, 0.0001f);
                        const auto completed = snapshot(optimizer);
                        resumed_ok &= !completed.empty() && completed == snapshot(resumed) && completed != initial &&
                                llama_adapter_optimizer_step_count(optimizer) == (uint64_t) step + 1;
                    }
                    std::vector<uint8_t> exported(llama_adapter_lora_export_buffer(adapter, nullptr, 0));
                    std::vector<uint8_t> resumed_export(llama_adapter_lora_export_buffer(clone, nullptr, 0));
                    resumed_ok &= !exported.empty() && llama_adapter_lora_export_buffer(adapter, exported.data(), exported.size()) == exported.size() &&
                            llama_adapter_lora_export_buffer(clone, resumed_export.data(), resumed_export.size()) == resumed_export.size() &&
                            exported == resumed_export && base == original;
                }
                if (!resumed_ok) {
                    fprintf(stderr, "Activation resume failed variant=%d reuse=%d steps=%llu/%llu pending=%llu/%llu optimizer=%s resumed=%s training=%s resumed_training=%s\n",
                            variant, (int) reuse,
                            (unsigned long long) llama_adapter_optimizer_step_count(optimizer),
                            (unsigned long long) llama_adapter_optimizer_step_count(resumed),
                            (unsigned long long) llama_adapter_optimizer_pending_tokens(optimizer),
                            (unsigned long long) llama_adapter_optimizer_pending_tokens(resumed),
                            llama_adapter_optimizer_error(optimizer), llama_adapter_optimizer_error(resumed),
                            llama_adapter_training_error(offloaded_layers), llama_adapter_training_error(resumed_training));
                }
                check(resumed_ok, "activation optimizer resume reproduces three updates and exported adapter bytes");
                check(!initial.empty() && llama_adapter_optimizer_load(optimizer, initial.data(), initial.size()) &&
                        llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr) && loss == first_loss,
                        "activation optimizer test restores reference parameters and derivatives");
                llama_adapter_training_free(resumed_training);
                llama_adapter_optimizer_free(resumed);
                llama_adapter_lora_free(clone);
                llama_adapter_optimizer_free(optimizer);
                check(device_equivalent(offloaded_layers), "activation graph refreshes after optimizer checkpoint restore");
                if (layer_bytes) {
                    auto limited = delegated;
                    limited.n_threads = 1;
                    auto * minimum_device = llama_adapter_training_init_checkpointed_ex(model, adapter, limited, nullptr,
                            &failure, error, sizeof(error));
                    const size_t minimum_bytes = llama_adapter_training_activation_workspace_size(minimum_device);
                    check(minimum_device && minimum_bytes > 1, "measure minimum-concurrency device workspace");
                    llama_adapter_training_free(minimum_device);
                    limited.activation_workspace_budget_bytes = minimum_bytes > 1 ? minimum_bytes - 1 : 1;
                    auto * refused_device = llama_adapter_training_init_checkpointed_ex(model, adapter, limited, nullptr,
                            &failure, error, sizeof(error));
                    check(!refused_device && failure == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED,
                        "insufficient device workspace is refused before compute");
                    llama_adapter_training_free(refused_device);
                }
                llama_adapter_training_free(offloaded);
                llama_adapter_training_free(offloaded_layers);
            }
            delegated.activation_workspace_budget_bytes = 0;
            auto * zero_budget = llama_adapter_training_init_checkpointed_ex(model, adapter, delegated, nullptr,
                    &failure, error, sizeof(error));
            check(!zero_budget && failure == LLAMA_ADAPTER_TRAINING_FAILURE_INVALID,
                "activation backend requires an explicit device workspace budget");
            llama_adapter_training_free(zero_budget);
        }

        const size_t recomputed_workspace = llama_adapter_training_workspace_size(recomputed);
        fprintf(stdout, "Qwen %s charged workspace: full=%zu recomputed=%zu bytes\n", mixed ? "mixed" : "F32", workspace, recomputed_workspace);
        check(recomputed_workspace > 0 && recomputed_workspace < workspace, "recomputation reduces charged workspace");
        check(llama_adapter_training_checkpoint_size(training) == 0 &&
            llama_adapter_training_checkpoint_size(recomputed) == 2*embd*4*sizeof(float), "preflight reports layer-boundary payload capacity");
        auto constrained = config;
        constrained.workspace_budget_bytes = recomputed_workspace;
        rejected = llama_adapter_training_init(model, adapter, constrained, error, sizeof(error));
        check(!rejected && strstr(error, "budget"), "full graph rejected under recomputation budget");
        llama_adapter_training_free(rejected);
        auto * bounded = llama_adapter_training_init_checkpointed(model, adapter, constrained, nullptr, error, sizeof(error));
        check(equivalent(bounded), "complete sequence fits recomputation budget");
        llama_adapter_training_free(bounded);
        struct boundary_store {
            std::map<uint32_t, FILE *> files;
            size_t written = 0, read = 0;
            bool fail_write = false, fail_read = false, fail_clear = false;
        } store;
        llama_adapter_checkpoint_store disk = {&store,
            [](void * data, uint32_t boundary, const void * bytes, size_t size) {
                auto & s = *(boundary_store *) data;
                if (s.fail_write) return false;
                FILE * file = tmpfile();
                if (!file) return false;
                s.files.emplace(boundary, file);
                const bool ok = fwrite(bytes, 1, size, file) == size && fflush(file) == 0;
                if (ok) s.written += size;
                return ok;
            },
            [](void * data, uint32_t boundary, void * bytes, size_t size) {
                auto & s = *(boundary_store *) data;
                const auto found = s.files.find(boundary);
                if (s.fail_read || found == s.files.end() || fseek(found->second, 0, SEEK_SET) != 0) return false;
                const bool ok = fread(bytes, 1, size, found->second) == size;
                if (ok) s.read += size;
                return ok;
            },
            [](void * data) {
                auto & s = *(boundary_store *) data;
                const bool had_files = !s.files.empty();
                for (const auto & file : s.files) fclose(file.second);
                s.files.clear();
                return !s.fail_clear || !had_files;
            }};
        auto * spilled = llama_adapter_training_init_checkpointed(model, adapter, config, &disk, error, sizeof(error));
        check(equivalent(spilled) && store.written == 2*embd*4*sizeof(float) && store.read == store.written && store.files.empty(),
            "disk boundaries reproduce gradients and are cleaned up");
        check(llama_adapter_training_workspace_size(spilled) + 2*embd*4*sizeof(float) == recomputed_workspace,
            "external boundaries excluded from charged RAM");
        store.fail_write = true;
        check(!llama_adapter_training_compute(spilled, tokens, labels, &loss, nullptr, nullptr) && store.files.empty() &&
            llama_adapter_training_gradient(spilled, first->name, nullptr, 0) == 0, "checkpoint write failure invalidates gradients");
        check(llama_adapter_training_failure_code(spilled) == LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "write failure is never retryable allocation failure");
        store.fail_write = false;
        store.fail_read = true;
        check(!llama_adapter_training_compute(spilled, tokens, labels, &loss, nullptr, nullptr) && store.files.empty() &&
            llama_adapter_training_gradient(spilled, first->name, nullptr, 0) == 0, "checkpoint read failure cleans partial run");
        check(llama_adapter_training_failure_code(spilled) == LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "read failure classification");
        store.fail_read = false;
        check(!llama_adapter_training_compute(spilled, tokens, labels, &loss, [](void * data) {
            return !((boundary_store *) data)->files.empty();
        }, &store) && store.files.empty(), "cancellation releases written layer checkpoints");
        check(llama_adapter_training_failure_code(spilled) == LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED, "checkpointed cancellation classification");
        store.fail_clear = true;
        check(!llama_adapter_training_compute(spilled, tokens, labels, &loss, nullptr, nullptr) && store.files.empty() &&
            llama_adapter_training_gradient(spilled, first->name, nullptr, 0) == 0, "post-compute cleanup failure invalidates gradients");
        check(llama_adapter_training_failure_code(spilled) == LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "cleanup failure classification");
        store.fail_clear = false;
        check(equivalent(spilled), "fresh checkpointed run recovers after failed attempts");
        check(llama_adapter_training_failure_code(spilled) == LLAMA_ADAPTER_TRAINING_FAILURE_NONE, "checkpointed success clears failure classification");
        auto reusable_config = config;
        reusable_config.reuse_graph_buffers = true;
        llama_adapter_training * reused_full;
        llama_adapter_training * reused_layers;
        {
            cpu_buffer_failure poisoned(0, true);
            reused_full = llama_adapter_training_init(model, adapter, reusable_config, error, sizeof(error));
            reused_layers = llama_adapter_training_init_checkpointed(model, adapter, reusable_config, &disk, error, sizeof(error));
            check(equivalent(reused_full) && equivalent(reused_layers), "poisoned reusable graph storage preserves every derivative and complete objective");
            // Repeated computation must not retain overwritten loss seeds, zero state,
            // input buffers or output derivatives from the previous invocation.
            check(equivalent(reused_full) && equivalent(reused_layers) && store.files.empty(), "reusable buffers preserve repeatability and scratch cleanup");
        }
        fprintf(stdout, "Qwen %s reusable workspace: full=%zu checkpointed=%zu; independent full=%zu checkpointed=%zu bytes\n",
            mixed ? "mixed" : "F32", llama_adapter_training_workspace_size(reused_full),
            llama_adapter_training_workspace_size(reused_layers), workspace, llama_adapter_training_workspace_size(spilled));
        if (mixed && reused_full) {
            check(llama_adapter_training_workspace_size(reused_full) < workspace, "mixed-format decoder graph reuses dead temporaries after accounting for planner metadata");
            auto tight = reusable_config;
            tight.workspace_budget_bytes = llama_adapter_training_workspace_size(reused_full);
            auto * fitting = llama_adapter_training_init(model, adapter, tight, error, sizeof(error));
            check(equivalent(fitting), "reusable complete graph fits its measured reservation");
            llama_adapter_training_free(fitting);
            tight.reuse_graph_buffers = false;
            auto * denied = llama_adapter_training_init(model, adapter, tight, error, sizeof(error));
            check(!denied && strstr(error, "requires") && strstr(error, "available"), "independent layout cannot silently exceed the smaller measured budget");
            llama_adapter_training_free(denied);
        }
        if (reused_layers) {
            cpu_buffer_failure fault(1);
            check(!llama_adapter_training_compute(reused_layers, tokens, labels, &loss, nullptr, nullptr) && fault.failures == 1 &&
                llama_adapter_training_failure_code(reused_layers) == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED &&
                llama_adapter_training_gradient(reused_layers, first->name, nullptr, 0) == 0 && store.files.empty(),
                "reusable decoder allocation failure is typed, clears scratch and exposes no partial gradients");
        }
        check(equivalent(reused_layers), "reusable graph recovers after allocation refusal");
        int reused_abort_count = 0;
        check(reused_full && !llama_adapter_training_compute(reused_full, tokens, labels, &loss, [](void * data) {
            return ++*(int *) data >= 8;
        }, &reused_abort_count) && reused_abort_count >= 8 &&
            llama_adapter_training_failure_code(reused_full) == LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED &&
            llama_adapter_training_gradient(reused_full, first->name, nullptr, 0) == 0,
            "cancellation after reusable graph work exposes no partial gradient");
        check(equivalent(reused_full), "repeated reusable graph restarts its complete objective after cancellation");
        auto tiled_config = config;
        tiled_config.output_tile_tokens = 1;
        auto * tiled_one = llama_adapter_training_init_checkpointed(model, adapter, tiled_config, &disk, error, sizeof(error));
        tiled_config.output_tile_tokens = 2;
        auto * tiled_two = llama_adapter_training_init_checkpointed(model, adapter, tiled_config, &disk, error, sizeof(error));
        auto reusable_tiled_config = tiled_config;
        reusable_tiled_config.reuse_graph_buffers = true;
        auto * reused_tiled = llama_adapter_training_init_checkpointed(model, adapter, reusable_tiled_config, &disk, error, sizeof(error));
        {
            cpu_buffer_failure fault(5);
            check(equivalent(reused_tiled) && fault.failures == 1 &&
                llama_adapter_training_output_tile_tokens(reused_tiled) == 1 && store.files.empty(),
                "reusable output buffers retain exact objective through a later-tile allocation refusal");
        }
        check(tiled_one && tiled_two && llama_adapter_training_output_tile_tokens(tiled_one) == 1 &&
            llama_adapter_training_output_tile_tokens(tiled_two) == 2 && llama_adapter_training_output_tile_tokens(training) == 0 &&
            llama_adapter_training_output_tile_tokens(nullptr) == 0, "explicit output tiles preserve reference mode");
        auto * allocation_retry = llama_adapter_training_init_checkpointed(model, adapter, tiled_config, &disk, error, sizeof(error));
        {
            // Three decoder allocations, then two head tiles: refuse the second
            // tile after the first already contributed to the head derivative.
            cpu_buffer_failure fault(5);
            check(equivalent(allocation_retry) && fault.failures == 1 &&
                llama_adapter_training_output_tile_tokens(allocation_retry) == 1 && store.files.empty(),
                "head allocation retry clears partial loss and derivatives before smaller tiles");
        }
        const std::string tile_binding(64, 'e');
        auto * tile_optimizer = llama_adapter_optimizer_init(adapter, llama_adapter_optimizer_default_params(),
            tile_binding.c_str(), error, sizeof(error));
        check(tile_optimizer && llama_adapter_optimizer_accumulate(tile_optimizer, allocation_retry) &&
            llama_adapter_optimizer_pending_tokens(tile_optimizer) == 3 &&
            !llama_adapter_optimizer_accumulate(tile_optimizer, allocation_retry) &&
            llama_adapter_optimizer_pending_tokens(tile_optimizer) == 3 && llama_adapter_optimizer_step_count(tile_optimizer) == 0,
            "retried tiles accumulate exactly one complete sequence with its original label count");
        llama_adapter_optimizer_free(tile_optimizer);
        llama_adapter_training_free(allocation_retry);
        auto * single_label = llama_adapter_training_init_checkpointed(model, adapter, config, &disk, error, sizeof(error));
        {
            const llama_token one_label[] = {-1, -1, -1, 5};
            cpu_buffer_failure fault(4);
            check(single_label && !llama_adapter_training_compute(single_label, tokens, one_label, &loss, nullptr, nullptr) &&
                fault.failures == 1 && llama_adapter_training_failure_code(single_label) == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED &&
                llama_adapter_training_output_tile_tokens(single_label) == config.n_tokens && store.files.empty() &&
                llama_adapter_training_gradient(single_label, first->name, nullptr, 0) == 0,
                "single-position allocation failure cannot retry an unchanged tile or omit its only label");
        }
        llama_adapter_training_free(single_label);
        if (tiled_two) {
            cpu_buffer_failure fault(0);
            check(!llama_adapter_training_compute(tiled_two, tokens, labels, &loss, [](void * data) {
                return ((cpu_buffer_failure *) data)->calls.load() >= 5;
            }, &fault) && llama_adapter_training_failure_code(tiled_two) == LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED &&
                llama_adapter_training_output_tile_tokens(tiled_two) == 2 && store.files.empty() &&
                llama_adapter_training_gradient(tiled_two, first->name, nullptr, 0) == 0,
                "cancellation during a later head tile is not retried and invalidates partial gradients");
        }
        check(equivalent(tiled_two), "fresh tiled run recovers after cancellation");
        auto invalid_tile = config;
        invalid_tile.output_tile_tokens = config.n_tokens+1;
        auto * invalid_tiled = llama_adapter_training_init_checkpointed_ex(model, adapter, invalid_tile, &disk, &failure, error, sizeof(error));
        check(!invalid_tiled && failure == LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, "reject output tile larger than complete sequence");
        llama_adapter_training_free(invalid_tiled);
        if (variant == 2 && tiled_one && recomputed) {
            // A large vocabulary makes the frozen head, rather than a decoder layer,
            // determine the peak. No budget, token or objective is changed on retry.
            const auto tile_budget = llama_adapter_training_workspace_size(tiled_one);
            check(tile_budget < llama_adapter_training_workspace_size(spilled), "head tiling lowers the conservative workspace bound");
            auto retry_config = config;
            retry_config.workspace_budget_bytes = tile_budget;
            auto * retried = llama_adapter_training_init_checkpointed_ex(model, adapter, retry_config, &disk, &failure, error, sizeof(error));
            check(retried && failure == LLAMA_ADAPTER_TRAINING_FAILURE_NONE &&
                llama_adapter_training_output_tile_tokens(retried) == 1 && equivalent(retried),
                "resource preflight shrinks head tiles without shortening the sequence or changing gradients");
            llama_adapter_training_free(retried);
        }
        auto ffn_config = config;
        ffn_config.reuse_graph_buffers = true;
        ffn_config.ffn_tile_tokens = 2;
        auto * ffn_two = llama_adapter_training_init_checkpointed(model, adapter, ffn_config, &disk, error, sizeof(error));
        if (!ffn_two) fprintf(stderr, "FFN initialization: %s\n", error);
        check(equivalent(ffn_two) && store.files.empty(), "token-local FFN tiles preserve full-sequence loss and every gradient");
        ffn_config.ffn_tile_tokens = 3;
        auto * ffn_three = llama_adapter_training_init_checkpointed(model, adapter, ffn_config, nullptr, error, sizeof(error));
        check(equivalent(ffn_three), "uneven final FFN tile preserves parameter and input derivatives");
        ffn_config.ffn_tile_tokens = 1;
        auto * ffn_one = llama_adapter_training_init_checkpointed(model, adapter, ffn_config, &disk, error, sizeof(error));
        check(equivalent(ffn_one) && llama_adapter_training_ffn_tile_tokens(ffn_one) == 1 &&
            llama_adapter_training_ffn_tile_tokens(training) == 0 && llama_adapter_training_ffn_tile_tokens(nullptr) == 0,
            "single-token FFN stages keep full attention and recurrent context");
        fprintf(stdout, "Qwen %s FFN workspace: whole-layer=%zu tile1=%zu tile2=%zu bytes\n", mixed ? "mixed" : "F32",
            llama_adapter_training_workspace_size(reused_layers), llama_adapter_training_workspace_size(ffn_one),
            llama_adapter_training_workspace_size(ffn_two));
        if (variant == 3) check(ffn_one && ffn_two && llama_adapter_training_workspace_size(ffn_one) < llama_adapter_training_workspace_size(ffn_two),
            "wide routed/shared FFN fixture requires actual token-tiling workspace reduction");
        if (ffn_one && ffn_two && llama_adapter_training_workspace_size(ffn_one) < llama_adapter_training_workspace_size(ffn_two)) {
            ffn_config.ffn_tile_tokens = 2;
            ffn_config.workspace_budget_bytes = llama_adapter_training_workspace_size(ffn_one);
            auto * constrained_ffn = llama_adapter_training_init_checkpointed_ex(model, adapter, ffn_config, &disk, &failure, error, sizeof(error));
            check(equivalent(constrained_ffn) && llama_adapter_training_ffn_tile_tokens(constrained_ffn) == 1,
                "FFN preflight shrinks token-local tiles while preserving every complete-sequence gradient");
            llama_adapter_training_free(constrained_ffn);
            ffn_config.workspace_budget_bytes = config.workspace_budget_bytes;
        }
        ffn_config.ffn_tile_tokens = 2;
        for (uint32_t fail_at : {3u, uint32_t(llama_model_n_layer(model))*3+4}) {
            auto * retried = llama_adapter_training_init_checkpointed(model, adapter, ffn_config, &disk, error, sizeof(error));
            {
                cpu_buffer_failure fault(fail_at);
                check(equivalent(retried) && fault.failures == 1 && store.files.empty() &&
                    llama_adapter_training_ffn_tile_tokens(retried) == 1,
                    "later FFN allocation failure resets partial forward or backward tiles without double counting");
            }
            llama_adapter_training_free(retried);
        }
        {
            cpu_buffer_failure fault(1);
            check(ffn_two && !llama_adapter_training_compute(ffn_two, tokens, labels, &loss, nullptr, nullptr) &&
                fault.failures == 1 && llama_adapter_training_ffn_tile_tokens(ffn_two) == 2 &&
                llama_adapter_training_failure_code(ffn_two) == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED && store.files.empty(),
                "attention allocation refusal never shortens its complete sequence");
        }
        {
            cpu_buffer_failure fault(2);
            check(ffn_one && !llama_adapter_training_compute(ffn_one, tokens, labels, &loss, nullptr, nullptr) &&
                fault.failures == 1 && llama_adapter_training_failure_code(ffn_one) == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED &&
                llama_adapter_training_gradient(ffn_one, first->name, nullptr, 0) == 0 && store.files.empty(),
                "minimum FFN tile exhaustion invalidates all gradients without retrying forever");
        }
        {
            cpu_buffer_failure fault(UINT32_MAX);
            check(ffn_two && !llama_adapter_training_compute(ffn_two, tokens, labels, &loss, [](void * data) {
                return ((cpu_buffer_failure *) data)->calls.load() >= 3;
            }, &fault) && llama_adapter_training_failure_code(ffn_two) == LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED &&
                llama_adapter_training_ffn_tile_tokens(ffn_two) == 2 && store.files.empty() &&
                llama_adapter_training_gradient(ffn_two, first->name, nullptr, 0) == 0,
                "cancellation after partial FFN work invalidates derivatives and is not a tile retry");
        }
        ffn_config.ffn_tile_tokens = config.n_tokens+1;
        auto * invalid_ffn = llama_adapter_training_init_checkpointed_ex(model, adapter, ffn_config, &disk, &failure, error, sizeof(error));
        check(!invalid_ffn && failure == LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, "reject FFN tile larger than complete input");
        llama_adapter_training_free(invalid_ffn);
        // Identical tiled execution must reproduce an interrupted optimizer update,
        // including pending accumulation; only the independent clone is changed.
        if (ffn_two && equivalent(ffn_two)) {
            const char * tile_binding = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
            auto settings = llama_adapter_optimizer_default_params();
            auto * optimizer = llama_adapter_optimizer_init(adapter, settings, tile_binding, error, sizeof(error));
            auto * clone = llama_adapter_lora_init_training(model, names.data(), names.size(), 2, 4.0f, 17);
            auto * resumed = llama_adapter_optimizer_init(clone, settings, tile_binding, error, sizeof(error));
            auto checkpoint = [](llama_adapter_optimizer * opt) {
                std::vector<uint8_t> bytes(llama_adapter_optimizer_save(opt, nullptr, 0));
                if (bytes.empty() || llama_adapter_optimizer_save(opt, bytes.data(), bytes.size()) != bytes.size()) bytes.clear();
                return bytes;
            };
            const auto initial = checkpoint(optimizer);
            bool ok = optimizer && resumed && !initial.empty() && llama_adapter_optimizer_accumulate(optimizer, ffn_two);
            ok &= !llama_adapter_optimizer_accumulate(optimizer, ffn_two) && llama_adapter_optimizer_pending_tokens(optimizer) == 3;
            const auto pending = checkpoint(optimizer);
            ok &= !pending.empty() && llama_adapter_optimizer_load(resumed, pending.data(), pending.size());
            ok &= llama_adapter_optimizer_step(optimizer, 0.0001f) && llama_adapter_optimizer_step(resumed, 0.0001f);
            ok &= checkpoint(optimizer) == checkpoint(resumed);
            check(ok, "tiled FFN gradients accumulate once and resumed optimizer update reproduces uninterrupted bytes");
            check(!initial.empty() && llama_adapter_optimizer_load(optimizer, initial.data(), initial.size()),
                "restore independent reference parameters after tiled optimizer verification");
            llama_adapter_optimizer_free(optimizer);
            llama_adapter_optimizer_free(resumed);
            llama_adapter_lora_free(clone);
            check(llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr),
                "refresh full-reference derivatives after restored adapter revision");
        }
        const llama_token objectives[][4] = {
            {1, -1, -1, -1}, {-1, -1, -1, 0}, {-1, 2, -1, -1},
            {1, -1, 3, -1}, {1, 2, 3, 0}, {-1, -1, -1, 0}
        };
        for (const auto & objective : objectives) {
            float dense_loss = NAN;
            check(llama_adapter_training_compute(training, tokens, objective, &dense_loss, nullptr, nullptr), "dense changing-mask objective");
            for (auto * candidate : {recomputed, spilled, tiled_one, tiled_two, reused_full, reused_layers, reused_tiled, ffn_one, ffn_two, ffn_three}) {
                float compact_loss = NAN;
                bool same = candidate && llama_adapter_training_compute(candidate, tokens, objective, &compact_loss, nullptr, nullptr);
                same &= fabsf(compact_loss-dense_loss) < 2e-6f;
                for (const auto & entry : adapter->ab_map) for (auto * p : {entry.second.a, entry.second.b}) {
                    std::vector<float> reference(ggml_nelements(p)), actual(reference.size());
                    same &= llama_adapter_training_gradient(training, p->name, reference.data(), reference.size()) == reference.size();
                    same &= llama_adapter_training_gradient(candidate, p->name, actual.data(), actual.size()) == actual.size();
                    double reference_energy = 0, difference_energy = 0;
                    for (size_t i = 0; i < reference.size(); ++i) {
                        reference_energy += (double) reference[i]*reference[i];
                        const double difference = (double) actual[i]-reference[i];
                        difference_energy += difference*difference;
                    }
                    same &= sqrt(difference_energy) <= 5e-4*sqrt(reference_energy)+1e-8;
                }
                check(same && store.files.empty(), "compacted head preserves every gradient for changing supervised positions");
                const auto reads = store.read, writes = store.written;
                check(llama_adapter_training_evaluate(candidate, tokens, objective, &compact_loss, nullptr, nullptr) &&
                    fabsf(compact_loss-dense_loss) < 2e-6f && store.read == reads && store.written == writes && store.files.empty(),
                    "compacted forward loss needs no saved activation boundaries");
            }
        }
        check(llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr), "restore original dense objective after mask comparisons");
        llama_adapter_training_free(tiled_one);
        llama_adapter_training_free(tiled_two);
        llama_adapter_training_free(reused_full);
        llama_adapter_training_free(reused_layers);
        llama_adapter_training_free(reused_tiled);
        llama_adapter_training_free(ffn_one);
        llama_adapter_training_free(ffn_two);
        llama_adapter_training_free(ffn_three);
        llama_adapter_training_free(spilled);
        llama_adapter_training_free(recomputed);
        if (variant >= 2) {
            check(base == original, "large-vocabulary or wide-FFN tiled training preserves the mapped base");
            llama_adapter_training_free(training);
            llama_adapter_lora_free(adapter);
            llama_model_free(model);
            continue;
        }
        const char * late_target = "blk.2.attn_output.weight";
        auto * late_adapter = llama_adapter_lora_init_training(model, &late_target, 1, 2, 4, 1);
        auto * late_full = llama_adapter_training_init(model, late_adapter, config, error, sizeof(error));
        auto * late_recomputed = llama_adapter_training_init_checkpointed(model, late_adapter, config, nullptr, error, sizeof(error));
        float late_loss = NAN, late_recomputed_loss = NAN;
        bool late_ok = late_adapter && late_full && late_recomputed &&
            llama_adapter_training_compute(late_full, tokens, labels, &late_loss, nullptr, nullptr) &&
            llama_adapter_training_compute(late_recomputed, tokens, labels, &late_recomputed_loss, nullptr, nullptr) && late_loss == late_recomputed_loss;
        if (late_adapter) for (auto * p : {late_adapter->ab_map.at(late_target).a, late_adapter->ab_map.at(late_target).b}) {
            std::vector<float> a(ggml_nelements(p)), b(a.size());
            late_ok &= llama_adapter_training_gradient(late_full, p->name, a.data(), a.size()) == a.size();
            late_ok &= llama_adapter_training_gradient(late_recomputed, p->name, b.data(), b.size()) == b.size();
            for (size_t i = 0; i < a.size(); ++i) late_ok &= fabsf(a[i]-b[i]) < 2e-5f;
        }
        check(late_ok, "recompute handles entirely frozen prefix layers");
        llama_adapter_training_free(late_full);
        llama_adapter_training_free(late_recomputed);
        llama_adapter_lora_free(late_adapter);
        const char * binding = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        auto settings = llama_adapter_optimizer_default_params();
        settings.gradient_clip = 0.1f;
        settings.epsilon = 1e-4f;
        auto small_state = settings;
        small_state.state_budget_bytes = 1;
        auto * bad_optimizer = llama_adapter_optimizer_init(adapter, small_state, binding, error, sizeof(error));
        check(!bad_optimizer && strstr(error, "budget"), "optimizer budget preflight");
        llama_adapter_optimizer_free(bad_optimizer);
        auto * optimizer = llama_adapter_optimizer_init(adapter, settings, binding, error, sizeof(error));
        check(optimizer != nullptr, "initialize AdamW");
        if (!optimizer) {
            llama_adapter_training_free(training); llama_adapter_lora_free(adapter); llama_model_free(model); continue;
        }
        auto save = [&](llama_adapter_optimizer * selected) {
            std::vector<uint8_t> bytes(llama_adapter_optimizer_save(selected, nullptr, 0));
            if (bytes.empty() || llama_adapter_optimizer_save(selected, bytes.data(), bytes.size()) != bytes.size()) bytes.clear();
            return bytes;
        };
        struct expected_parameter { ggml_tensor * tensor; std::vector<float> values; std::vector<double> gradient; };
        std::map<std::string, expected_parameter> expected;
        for (const auto & entry : adapter->ab_map) for (auto * p : {entry.second.a, entry.second.b}) {
            expected.emplace(p->name, expected_parameter{p, std::vector<float>((float *) p->data, (float *) p->data+ggml_nelements(p)),
                std::vector<double>(ggml_nelements(p))});
        }
        llama_token short_labels[] = {-1, -1, -1, 5};
        bool accumulated = true;
        for (const auto * selected : {labels, short_labels}) {
            accumulated &= llama_adapter_training_compute(training, tokens, selected, &loss, nullptr, nullptr);
            for (auto & p : expected) {
                std::vector<float> g(p.second.gradient.size());
                accumulated &= llama_adapter_training_gradient(training, p.first.c_str(), g.data(), g.size()) == g.size();
                for (size_t i = 0; i < g.size(); ++i) p.second.gradient[i] += g[i]*(selected == labels ? 3.0 : 1.0)/4.0;
            }
            accumulated &= llama_adapter_optimizer_accumulate(optimizer, training);
            accumulated &= !llama_adapter_optimizer_accumulate(optimizer, training);
        }
        check(accumulated && llama_adapter_optimizer_pending_tokens(optimizer) == 4, "token-weighted accumulation consumes each compute once");
        const auto pending = save(optimizer);
        check(!pending.empty(), "checkpoint includes pending accumulation");
        if (pending.empty()) {
            llama_adapter_optimizer_free(optimizer); llama_adapter_training_free(training); llama_adapter_lora_free(adapter); llama_model_free(model); continue;
        }
        std::vector<uint8_t> undersized(pending.size() - 1, 0x5a);
        check(llama_adapter_optimizer_save(optimizer, undersized.data(), undersized.size()) == pending.size() &&
            std::all_of(undersized.begin(), undersized.end(), [](uint8_t b) { return b == 0x5a; }), "undersized checkpoint destination untouched");
        check(!llama_adapter_optimizer_step(optimizer, NAN) && save(optimizer) == pending, "invalid step preserves checkpoint");
        auto & last_parameter = expected.rbegin()->second;
        auto * last_value = (float *) last_parameter.tensor->data + last_parameter.values.size() - 1;
        const float original_last = *last_value;
        *last_value = std::numeric_limits<float>::max();
        const bool overflow_rejected = !llama_adapter_optimizer_step(optimizer, std::numeric_limits<float>::max());
        *last_value = original_last;
        check(overflow_rejected && save(optimizer) == pending, "late nonfinite candidate commits no parameters or state");
        auto * clone = llama_adapter_lora_init_training(model, names.data(), names.size(), 2, 4.0f, 17);
        auto * resumed = llama_adapter_optimizer_init(clone, settings, binding, error, sizeof(error));
        auto * resumed_training = llama_adapter_training_init(model, clone, config, error, sizeof(error));
        check(clone && resumed && resumed_training, "create independent resume context");
        if (!resumed || !resumed_training || pending.empty()) {
            llama_adapter_optimizer_free(resumed); llama_adapter_training_free(resumed_training); llama_adapter_lora_free(clone);
            llama_adapter_optimizer_free(optimizer); llama_adapter_training_free(training); llama_adapter_lora_free(adapter); llama_model_free(model); continue;
        }
        const auto before_restore = save(resumed);
        auto corrupted = pending;
        auto * checkpoint_meta = gguf_init_from_buffer(pending.data(), pending.size(), {true, nullptr});
        const int64_t last_tensor = gguf_get_n_tensors(checkpoint_meta) - 1;
        const size_t last_offset = gguf_get_data_offset(checkpoint_meta) + gguf_get_tensor_offset(checkpoint_meta, last_tensor) + gguf_get_tensor_size(checkpoint_meta, last_tensor) - sizeof(float);
        const float invalid = NAN;
        memcpy(corrupted.data()+last_offset, &invalid, sizeof(invalid));
        check(!llama_adapter_optimizer_load(resumed, corrupted.data(), corrupted.size()) && save(resumed) == before_restore, "late corrupt payload restore is atomic");
        check(!llama_adapter_optimizer_load(resumed, pending.data(), last_offset) && save(resumed) == before_restore, "truncated checkpoint rejected");
        gguf_set_val_u32(checkpoint_meta, "optimizer.version", 1);
        corrupted = pending;
        gguf_get_meta_data(checkpoint_meta, corrupted.data());
        check(!llama_adapter_optimizer_load(resumed, corrupted.data(), corrupted.size()) && save(resumed) == before_restore,
            "checkpoint with quantized-activation objective is rejected atomically");
        gguf_set_val_u32(checkpoint_meta, "optimizer.version", 2);
        gguf_set_val_str(checkpoint_meta, "optimizer.binding.sha256", "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
        corrupted = pending;
        gguf_get_meta_data(checkpoint_meta, corrupted.data());
        check(!llama_adapter_optimizer_load(resumed, corrupted.data(), corrupted.size()) && save(resumed) == before_restore, "different manifest binding rejected");
        gguf_set_val_str(checkpoint_meta, "optimizer.binding.sha256", binding);
        gguf_set_val_f32(checkpoint_meta, "optimizer.beta1", 0.5f);
        gguf_get_meta_data(checkpoint_meta, corrupted.data());
        check(!llama_adapter_optimizer_load(resumed, corrupted.data(), corrupted.size()) && save(resumed) == before_restore, "different AdamW settings rejected");
        gguf_free(checkpoint_meta);
        bool resumed_ok = llama_adapter_training_compute(resumed_training, tokens, labels, &loss, nullptr, nullptr);
        resumed_ok &= llama_adapter_optimizer_load(resumed, pending.data(), pending.size());
        check(resumed_ok && save(resumed) == pending && llama_adapter_optimizer_pending_tokens(resumed) == 4 &&
            !llama_adapter_optimizer_accumulate(resumed, resumed_training), "restore exact weights and state and invalidate old gradients");
        double squared_norm = 0;
        for (const auto & p : expected) for (double g : p.second.gradient) squared_norm += g*g;
        const double clipping = std::min(1.0, settings.gradient_clip/sqrt(squared_norm));
        const float rate = 0.005f;
        bool trained = llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr);
        trained &= llama_adapter_optimizer_step(optimizer, rate) && llama_adapter_optimizer_step(resumed, rate);
        check(trained && llama_adapter_training_gradient(training, first->name, nullptr, 0) == 0 &&
            !llama_adapter_optimizer_accumulate(optimizer, training), "committed step invalidates unconsumed gradients");
        bool numerical = true;
        for (const auto & p : expected) for (size_t i = 0; i < p.second.values.size(); ++i) {
            const double g = p.second.gradient[i]*clipping;
            const double reference = p.second.values[i]*(1.0-rate*settings.weight_decay) - rate*g/(fabs(g)+settings.epsilon);
            numerical &= fabs(((const float *) p.second.tensor->data)[i] - reference) < 2e-7;
        }
        check(numerical && clipping < 1.0, "AdamW matches independent token-weighted clipped update");
        check(save(resumed) == save(optimizer), "pending-gradient resume matches first committed step");
        for (int step = 1; step < 30; ++step) {
            for (const auto * selected : {labels, short_labels}) {
                trained &= llama_adapter_training_compute(training, tokens, selected, &loss, nullptr, nullptr);
                trained &= llama_adapter_optimizer_accumulate(optimizer, training);
                trained &= llama_adapter_training_compute(resumed_training, tokens, selected, &loss, nullptr, nullptr);
                trained &= llama_adapter_optimizer_accumulate(resumed, resumed_training);
            }
            trained &= llama_adapter_optimizer_step(optimizer, rate) && llama_adapter_optimizer_step(resumed, rate);
        }
        check(trained && llama_adapter_optimizer_step_count(optimizer) == 30 && llama_adapter_optimizer_pending_tokens(optimizer) == 0 &&
            save(optimizer) == save(resumed), "resumed and uninterrupted AdamW checkpoints match exactly");
        const auto completed = save(optimizer);
        check(llama_adapter_optimizer_load(resumed, completed.data(), completed.size()) && save(resumed) == completed, "completed-step checkpoint roundtrip");
        llama_adapter_optimizer_free(resumed);
        llama_adapter_training_free(resumed_training);
        llama_adapter_lora_free(clone);
        llama_adapter_optimizer_free(optimizer);
        trained &= llama_adapter_training_compute(training, tokens, labels, &loss, nullptr, nullptr);
        fprintf(stdout, "Qwen %s loss: %.6f -> %.6f\n", mixed ? "mixed" : "F32", first_loss, loss);
        check(trained && loss < first_loss - 0.02f, "adapter-only loss reduction");
        const size_t export_size = llama_adapter_lora_export_buffer(adapter, nullptr, 0);
        std::vector<uint8_t> exported(export_size);
        check(export_size && llama_adapter_lora_export_buffer(adapter, exported.data(), export_size) == export_size, "export trained Qwen fixture adapter");
        auto * imported = llama_adapter_lora_init_from_buffer(model, exported.data(), exported.size());
        check(imported && fabs(inference_loss(imported) - loss) < 1e-3, "reimported F16 adapter preserves trained loss");
        std::map<ggml_backend_buffer_type_t, size_t> merge_bytes;
        size_t merge_scratch = 0;
        check(llama_adapter_lora_plan_merge(imported, 1.0f, merge_bytes, merge_scratch) &&
            !merge_bytes.empty() && merge_scratch != 0, "plan bounded inference projection replacement");
        check(!llama_adapter_lora_init_merged(adapter, 1.0f) &&
            !llama_adapter_lora_init_merged(imported, 0.0f), "merge rejects trainable or inactive adapters");
        auto * merged = llama_adapter_lora_init_merged(imported, 1.0f);
        check(merged && fabs(inference_loss(merged) - inference_loss(imported)) < 2e-3,
            "merged F16 projections agree with ordinary inference adapter");
        if (merged) {
            auto * context = llama_init_from_model(model, inference_params);
            float wrong_scale = 0.5f;
            check(context && llama_set_adapters_lora(context, &merged, 1, &wrong_scale) != 0,
                "reject scale changes after merge");
            llama_free(context);
        }
        llama_adapter_lora_free(merged);

        auto * cold = llama_init_from_model(model, inference_params);
        auto * prefix = llama_init_from_model(model, inference_params);
        auto * restored = llama_init_from_model(model, inference_params);
        bool same = cold && prefix && restored;
        if (same) {
            same = llama_decode(cold, llama_batch_get_one(tokens, 4)) == 0 &&
                llama_decode(prefix, llama_batch_get_one(tokens, 2)) == 0;
            const auto size = llama_state_seq_get_size_ext(prefix, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            std::vector<uint8_t> state(size);
            same = same && size != 0 &&
                llama_state_seq_get_data_ext(prefix, state.data(), size, 0, LLAMA_STATE_SEQ_FLAGS_NONE) == size &&
                llama_state_seq_set_data_ext(restored, state.data(), size, 0, LLAMA_STATE_SEQ_FLAGS_NONE) == size &&
                llama_memory_seq_pos_max(llama_get_memory(restored), 0) == 1 &&
                llama_decode(restored, llama_batch_get_one(tokens + 2, 2)) == 0;
            if (same) {
                const auto * a = llama_get_logits(cold);
                const auto * b = llama_get_logits(restored);
                for (uint32_t i = 0; i < vocab; ++i) {
                    same &= std::isfinite(a[i]) && std::isfinite(b[i]) && fabsf(a[i] - b[i]) < 1e-3f;
                }
            }
        }
        check(same, "full hybrid sequence prefix restores into a fresh context with matching suffix logits");
        llama_free(restored);
        llama_free(prefix);
        llama_free(cold);

        auto * evaluation_adapter = llama_adapter_lora_init_training_from_adapter(imported);
        check(evaluation_adapter != nullptr, "copy exported values into CPU F32 evaluation parameters");
        if (evaluation_adapter) {
            auto * evaluation = llama_adapter_training_init_checkpointed(model, evaluation_adapter, config, nullptr, error, sizeof(error));
            float exported_loss = 0;
            check(evaluation && llama_adapter_training_evaluate(evaluation, tokens, labels, &exported_loss, nullptr, nullptr) &&
                fabs(exported_loss - inference_loss(imported)) < 1e-3, "exported-value masked loss agrees with inference");
            std::vector<uint8_t> roundtrip(llama_adapter_lora_export_buffer(evaluation_adapter, nullptr, 0));
            check(llama_adapter_lora_export_buffer(evaluation_adapter, roundtrip.data(), roundtrip.size()) == roundtrip.size() &&
                roundtrip == exported, "evaluation preserves exported adapter bytes");
            llama_adapter_training_free(evaluation);
            llama_adapter_lora_free(evaluation_adapter);
        }
        llama_adapter_lora_free(imported);
        check(base == original, "mapped base bytes unchanged");
        llama_adapter_training_free(training);
        llama_adapter_lora_free(adapter);
        llama_model_free(model);
    }
    return {pass, total};
}

static bool test_adapter_optimizer(llama_model * model, llama_adapter_lora * adapter) {
    auto * ctx = ggml_init({4*1024*1024, nullptr, false});
    auto * weight = model->layers[0].wo;
    const auto pair = adapter->ab_map.at(weight->name);
    std::vector<uint8_t> original(ggml_nbytes(weight));
    ggml_backend_tensor_get(weight, original.data(), 0, original.size());
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 1);
    for (int j = 0; j < 32; ++j) ((float *) input->data)[j] = cosf(j*0.3f);
    auto * labels = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    *(int32_t *) labels->data = 3;
    auto * base = ggml_mul_mat(ctx, weight, input);
    auto * delta = ggml_scale(ctx, ggml_mul_mat(ctx, pair.b, ggml_mul_mat(ctx, pair.a, input)), pair.get_scale(adapter->alpha, 1.0f));
    auto * loss = ggml_cross_entropy_loss_sparse(ctx, ggml_add(ctx, base, delta), labels);
    ggml_set_loss(loss);
    auto * backward = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(backward, loss);
    ggml_build_backward_expand(ctx, backward, nullptr);
    auto * optimizer = ggml_graph_dup(ctx, backward, true);
    auto * configuration = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
    for (auto * parameter : {pair.a, pair.b}) {
        auto * m = ggml_dup_tensor(ctx, parameter);
        auto * v = ggml_dup_tensor(ctx, parameter);
        ggml_set_f32(m, 0);
        ggml_set_f32(v, 0);
        ggml_build_forward_expand(optimizer, ggml_opt_step_adamw(ctx, parameter,
            ggml_graph_get_grad(backward, parameter), m, v, configuration));
    }
    float first_loss = 0;
    bool ok = true;
    for (int step = 1; step <= 80; ++step) {
        float settings[] = {0.03f, 0.9f, 0.999f, 1e-8f, 0.01f, 1.0f/(1.0f-powf(0.9f, (float) step)), 1.0f/(1.0f-powf(0.999f, (float) step))};
        memcpy(configuration->data, settings, sizeof(settings));
        ggml_graph_reset(backward);
        ok &= ggml_graph_compute_with_ctx(ctx, optimizer, 2) == GGML_STATUS_SUCCESS;
        if (step == 1) first_loss = *(float *) loss->data;
    }
    const float last_loss = *(float *) loss->data;
    ok &= std::isfinite(last_loss) && last_loss < first_loss*0.05f;
    ok &= ggml_graph_get_grad(backward, weight) == nullptr;
    std::vector<uint8_t> after(original.size());
    ggml_backend_tensor_get(weight, after.data(), 0, after.size());
    ok &= after == original;
    fprintf(stdout, "adapter matrix overfit: %.6f -> %.6f: %s\n", first_loss, last_loss, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok;
}

static std::pair<int, int> test_adapter_buffer() {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * label) {
        ++total;
        pass += value;
        if (!value) fprintf(stderr, "adapter buffer: %s failed\n", label);
    };
    auto pack = [](gguf_context * meta, ggml_context * ctx) {
        size_t size = gguf_get_meta_size(meta);
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            size = std::max(size, gguf_get_meta_size(meta) + gguf_get_tensor_offset(meta, gguf_find_tensor(meta, t->name)) + ggml_nbytes(t));
        }
        std::vector<uint8_t> bytes(size, 0);
        gguf_get_meta_data(meta, bytes.data());
        return bytes;
    };
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "llama");
    gguf_set_val_str(meta, "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta, "llama.vocab_size", 8);
    gguf_set_val_u32(meta, "llama.context_length", 32);
    gguf_set_val_u32(meta, "llama.embedding_length", 32);
    gguf_set_val_u32(meta, "llama.block_count", 1);
    gguf_set_val_u32(meta, "llama.feed_forward_length", 32);
    gguf_set_val_u32(meta, "llama.attention.head_count", 1);
    gguf_set_val_u32(meta, "llama.attention.head_count_kv", 1);
    gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    auto tensor = [&](const char * name, int64_t x, int64_t y) {
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x, y);
        ggml_set_name(t, name);
        gguf_add_tensor(meta, t);
    };
    tensor("token_embd.weight", 32, 8);
    tensor("output_norm.weight", 32, 1);
    tensor("blk.0.attn_norm.weight", 32, 1);
    tensor("blk.0.ffn_norm.weight", 32, 1);
    for (const char * name : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"}) {
        tensor((std::string("blk.0.") + name + ".weight").c_str(), 32, 32);
    }
    auto base = pack(meta, ctx);
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_buffer_view(base.data(), base.size(), params);
    check(model != nullptr, "tiny mapped base");
    gguf_free(meta);
    ggml_free(ctx);
    if (model) {
        const char * target = "blk.0.attn_output.weight";
        auto * initialized = llama_adapter_lora_init_training(model, &target, 1, 2, 4.0f, 20260920);
        check(initialized != nullptr, "initialize training parameters");
        if (initialized) {
            const auto pair = initialized->ab_map.at(target);
            check(std::all_of((float *) pair.b->data, (float *) pair.b->data + ggml_nelements(pair.b), [](float value) { return value == 0.0f; }), "initial neutral B");
            const size_t size = llama_adapter_lora_export_buffer(initialized, nullptr, 0);
            std::vector<uint8_t> bytes(size, 0x7f);
            check(size > 0, "export size");
            check(llama_adapter_lora_export_buffer(initialized, bytes.data(), size-1) == size && bytes[0] == 0x7f, "undersized buffer unchanged");
            check(llama_adapter_lora_export_buffer(initialized, bytes.data(), size) == size, "F16 export");
            auto * same = llama_adapter_lora_init_training(model, &target, 1, 2, 4.0f, 20260920);
            std::vector<uint8_t> repeated(size);
            check(same && llama_adapter_lora_export_buffer(same, repeated.data(), size) == size && repeated == bytes, "deterministic initialization");
            llama_adapter_lora_free(same);
            check(test_adapter_optimizer(model, initialized), "adapter-only AdamW overfit");
            check(llama_adapter_lora_export_buffer(initialized, bytes.data(), size) == size && bytes != repeated, "trained export differs");
            auto * imported = llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size());
            check(imported != nullptr, "trained F16 import");
            if (imported) {
                float f32[64];
                ggml_fp16_t f16[64];
                ggml_backend_tensor_get(imported->ab_map.at(target).b, f16, 0, sizeof(f16));
                ggml_fp16_to_fp32_row(f16, f32, 64);
                bool close = true;
                for (int j = 0; j < 64; ++j) close &= fabsf(f32[j] - ((float *) pair.b->data)[j]) < 0.001f;
                check(close, "export preserves learned weights");
                auto * copy = llama_adapter_lora_init_training_from_adapter(imported);
                check(copy != nullptr, "copy loaded F16 adapter");
                if (copy) {
                    const auto * copied = copy->ab_map.at(target).b;
                    check(copied->type == GGML_TYPE_F32 && (copied->flags & GGML_TENSOR_FLAG_PARAM) &&
                        ggml_backend_buffer_is_host(copied->buffer) && memcmp(copied->data, f32, sizeof(f32)) == 0,
                        "copy expands exact F16 values into independent trainable CPU parameters");
                    ((float *) copied->data)[0] += 1.0f;
                    std::vector<uint8_t> unchanged(size);
                    check(llama_adapter_lora_export_buffer(imported, unchanged.data(), unchanged.size()) == size && unchanged == bytes,
                        "editing the copy leaves source adapter unchanged");
                    llama_adapter_lora_free(copy);
                }
                const auto active = model->loras.size();
                const float saved_alpha = imported->alpha;
                for (float alpha : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN()}) {
                    imported->alpha = alpha;
                    check(!llama_adapter_lora_init_training_from_adapter(imported) && model->loras.size() == active,
                        "invalid copy alpha leaves no registered adapter");
                }
                imported->alpha = saved_alpha;
                imported->alora_invocation_tokens = {1};
                check(!llama_adapter_lora_init_training_from_adapter(imported), "activated adapter copy rejected");
                imported->alora_invocation_tokens.clear();
                const ggml_fp16_t invalid_half = ggml_fp32_to_fp16(std::numeric_limits<float>::infinity());
                auto * source_b = imported->ab_map.at(target).b;
                ggml_backend_tensor_set(source_b, &invalid_half, ggml_nbytes(source_b)-sizeof(invalid_half), sizeof(invalid_half));
                check(!llama_adapter_lora_init_training_from_adapter(imported) && model->loras.size() == active,
                    "late nonfinite F16 value releases incomplete copy");
            }
            llama_adapter_lora_free(imported);
            auto * f32_copy = llama_adapter_lora_init_training_from_adapter(initialized);
            check(f32_copy && memcmp(f32_copy->ab_map.at(target).b->data, pair.b->data, ggml_nbytes(pair.b)) == 0,
                "F32 copy preserves values without F16 rounding");
            llama_adapter_lora_free(f32_copy);
            ((float *) pair.b->data)[0] = std::numeric_limits<float>::infinity();
            check(llama_adapter_lora_export_buffer(initialized, bytes.data(), size) == 0, "nonfinite export rejected");
            const auto active = model->loras.size();
            check(!llama_adapter_lora_init_training_from_adapter(initialized) && model->loras.size() == active,
                "nonfinite F32 copy rejected without registration leak");
            llama_adapter_lora_free(initialized);
        }
        const char * duplicate[] = {target, target};
        check(!llama_adapter_lora_init_training_from_adapter(nullptr), "null adapter copy rejected");
        check(!llama_adapter_lora_init_training(model, duplicate, 2, 2, 4.0f, 1), "duplicate targets rejected");
        const char * unknown = "missing.weight";
        check(!llama_adapter_lora_init_training(model, &unknown, 1, 2, 4.0f, 1), "unknown target rejected");
        ctx = ggml_init({1024*1024, nullptr, true});
        meta = gguf_init_empty();
        gguf_set_val_str(meta, "general.architecture", "llama");
        gguf_set_val_str(meta, "general.type", "adapter");
        gguf_set_val_str(meta, "adapter.type", "lora");
        gguf_set_val_f32(meta, "adapter.lora.alpha", 4.0f);
        gguf_set_val_u64(meta, "adapter.training.optimizer_steps", 42);
        tensor("blk.0.attn_output.weight.lora_a", 32, 2);
        tensor("blk.0.attn_output.weight.lora_b", 2, 32);
        auto bytes = pack(meta, ctx);
        auto * adapter = llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size());
        check(adapter != nullptr, "valid borrowed adapter");
        if (adapter) {
            std::vector<uint8_t> exported(llama_adapter_lora_export_buffer(adapter, nullptr, 0));
            check(llama_adapter_lora_export_buffer(adapter, exported.data(), exported.size()) == exported.size(), "imported export");
            auto * metadata = gguf_init_from_buffer(exported.data(), exported.size(), {true, nullptr});
            const int64_t key = metadata ? gguf_find_key(metadata, "adapter.training.optimizer_steps") : -1;
            check(key >= 0 && gguf_get_val_u64(metadata, key) == 42, "typed provenance survives export");
            gguf_free(metadata);
        }
        llama_adapter_lora_free(adapter);
        check(!llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size()-1), "truncated payload");
        const float invalid = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(bytes.data()+gguf_get_meta_size(meta), &invalid, sizeof(invalid));
        check(!llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size()), "non-finite weights");
        gguf_set_val_str(meta, "adapter.lora.alpha", "invalid");
        bytes = pack(meta, ctx);
        check(!llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size()), "wrong metadata type");
        gguf_set_val_f32(meta, "adapter.lora.alpha", 4.0f);
        gguf_set_val_str(meta, "general.architecture", "qwen3next");
        bytes = pack(meta, ctx);
        check(!llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size()), "wrong architecture");
        gguf_set_val_str(meta, "general.architecture", "llama");
        tensor("output_norm.weight", 32, 1);
        bytes = pack(meta, ctx);
        check(!llama_adapter_lora_init_from_buffer(model, bytes.data(), bytes.size()), "unsupported tensor");
        check(!llama_adapter_lora_init_from_buffer(model, nullptr, 0), "empty buffer");
        gguf_free(meta);
        ggml_free(ctx);
        llama_model_free(model);
    }
    fprintf(stdout, "adapter buffer: %d/%d passed\n", pass, total);
    return {pass, total};
}

static void print_usage() {
    printf("usage: test-gguf [seed]\n");
    printf("  if no seed is unspecified then a random seed is used\n");
}

// Stable maximum strides must produce identical state and continuation across live growth.
static std::pair<int, int> test_live_kv_capacity() {
    int pass = 0, total = 0;
    auto check = [&](bool value, const char * name) {
        ++total;
        if (value) ++pass;
        else fprintf(stderr, "live KV: %s failed\n", name);
    };
    auto * tensors = ggml_init({1024*1024, nullptr, true});
    auto * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "llama");
    gguf_set_val_str(meta, "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta, "llama.vocab_size", 16);
    gguf_set_val_u32(meta, "llama.context_length", 262144);
    gguf_set_val_u32(meta, "llama.embedding_length", 128);
    gguf_set_val_u32(meta, "llama.block_count", 1);
    gguf_set_val_u32(meta, "llama.feed_forward_length", 256);
    gguf_set_val_u32(meta, "llama.attention.head_count", 2);
    gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    size_t payload = 0;
    auto tensor = [&](const char * name, int64_t a, int64_t b = 1) {
        auto * t = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, a, b);
        ggml_set_name(t, name); gguf_add_tensor(meta, t);
        payload += GGML_PAD(ggml_nbytes(t), gguf_get_alignment(meta));
    };
    tensor("token_embd.weight", 128, 16);
    tensor("output_norm.weight", 128);
    tensor("output.weight", 128, 16);
    tensor("blk.0.attn_norm.weight", 128);
    tensor("blk.0.attn_q.weight", 128, 128);
    tensor("blk.0.attn_k.weight", 128, 128);
    tensor("blk.0.attn_v.weight", 128, 128);
    tensor("blk.0.attn_output.weight", 128, 128);
    tensor("blk.0.ffn_norm.weight", 128);
    tensor("blk.0.ffn_gate.weight", 128, 256);
    tensor("blk.0.ffn_up.weight", 128, 256);
    tensor("blk.0.ffn_down.weight", 256, 128);
    const auto header = gguf_get_meta_size(meta);
    std::vector<uint8_t> blob(header + payload);
    gguf_get_meta_data(meta, blob.data());
    std::mt19937 rng(913);
    std::uniform_real_distribution<float> random(-0.04f, 0.04f);
    for (int i = 0; i < gguf_get_n_tensors(meta); ++i) {
        auto * t = ggml_get_tensor(tensors, gguf_get_tensor_name(meta, i));
        auto * values = (float *) (blob.data() + header + gguf_get_tensor_offset(meta, i));
        for (int64_t j = 0; j < ggml_nelements(t); ++j)
            values[j] = strstr(t->name, "norm") ? 1.0f : random(rng);
    }
    // Fixture construction infers architecture tensors; copying a real GGUF remains strict.
    auto mp_cpu = llama_model_default_params();
    mp_cpu.n_gpu_layers = 0;
    auto * copied = llama_model_load_from_buffer(blob.data(), blob.size(), mp_cpu);
    check(copied != nullptr, "copied GGUF keeps optional tensors absent");
    llama_model_free(copied);
    auto * metadata_only = gguf_init_empty();
    gguf_set_kv(metadata_only, meta);
    auto * inferred = llama_model_init_from_user(metadata_only, [](ggml_tensor * t, void *) {
        std::vector<uint8_t> zero(ggml_nbytes(t));
        ggml_backend_tensor_set(t, zero.data(), 0, zero.size());
    }, nullptr, mp_cpu);
    check(inferred != nullptr, "synthetic models infer tensor metadata");
    llama_model_free(inferred);
    gguf_free(metadata_only);
    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
        has_gpu |= ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    auto state = [](llama_context * ctx) {
        std::vector<uint8_t> data(llama_state_seq_get_size(ctx, 0));
        GGML_ASSERT(llama_state_seq_get_data(ctx, data.data(), data.size(), 0) == data.size());
        return data;
    };
    auto cache_bytes = [](llama_context * ctx) {
        size_t size = 0;
        for (const auto & entry : llama_get_memory_breakdown(ctx)) size += entry.second.context - entry.second.output;
        return size;
    };
    for (bool gpu : {false, true}) {
        if (gpu && !has_gpu) continue;
        auto mp = llama_model_default_params(); mp.n_gpu_layers = gpu ? 99 : 0;
        auto * model = llama_model_load_from_buffer_view(blob.data(), blob.size(), mp);
        check(model != nullptr, "random model load");
        if (!model) continue;
        for (auto quant : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            for (bool flash : {false, true}) {
                if (!flash && quant != GGML_TYPE_F16) continue;
                auto cp = llama_context_default_params();
                cp.n_ctx = 1024; cp.n_batch = cp.n_ubatch = 64; cp.n_outputs_max = 1;
                cp.n_threads = cp.n_threads_batch = 2; cp.offload_kqv = gpu;
                cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
                cp.type_k = cp.type_v = quant;
                auto * fixed = llama_init_from_model(model, cp);
                cp.n_ctx_initial = 256;
                auto * growing = llama_init_from_model(model, cp);
                check(fixed && growing, "context creation for placement/layout/quantization");
                if (fixed && growing) {
                    check(llama_n_ctx(growing) == 1024 && llama_n_ctx_allocated(growing) == 256, "logical maximum distinct from backing");
                    // CUDA allocation granularity can exceed this deliberately tiny fixture.
                    // Its startup saving is verified separately with the 32K/256K fixture.
                    if (!gpu) check(cache_bytes(growing) < cache_bytes(fixed), "CPU startup commits less than maximum");
                    const auto before_plan = state(growing);
                    const auto initial_bytes = cache_bytes(growing);
                    const auto maximum_plan = llama_plan_context_capacity(growing, 1024);
                    size_t maximum_kv = 0;
                    for (const auto & item : maximum_plan) maximum_kv += item.second.context - item.second.output;
                    check(initial_bytes <= maximum_kv && cache_bytes(growing) == initial_bytes &&
                        state(growing) == before_plan && llama_n_ctx_allocated(growing) == 256,
                        "planning preserves live backing, state and capacity");
                    check(llama_set_n_ctx_allocated(growing, 1024), "commit the preflighted maximum before decoding");
                    bool bounded = true;
                    for (const auto & [type, actual] : llama_get_memory_breakdown(growing)) {
                        const auto planned = maximum_plan.find(type);
                        const bool buffer_bounded = planned != maximum_plan.end() &&
                            actual.context + actual.compute <= planned->second.context + planned->second.compute;
                        if (!buffer_bounded) {
                            fprintf(stderr, "live KV capacity: gpu=%d flash=%d quant=%s buffer=%s actual_context=%zu actual_compute=%zu planned_context=%zu planned_compute=%zu planned_present=%d\n",
                                    (int) gpu, (int) flash, ggml_type_name(quant), ggml_backend_buft_name(type),
                                    actual.context, actual.compute,
                                    planned == maximum_plan.end() ? 0 : planned->second.context,
                                    planned == maximum_plan.end() ? 0 : planned->second.compute,
                                    (int) (planned != maximum_plan.end()));
                        }
                        bounded &= buffer_bounded;
                    }
                    check(bounded, "capacity plan includes every resident cache and compute buffer");
                    check(llama_set_n_ctx_allocated(growing, 256) && state(growing) == before_plan,
                        "restore empty initial backing after capacity plan verification");
                    bool equivalent = true;
                    for (int pos = 0; pos < 640 && equivalent; ++pos) {
                        if (pos >= (int) llama_n_ctx_allocated(growing))
                            equivalent = llama_set_n_ctx_allocated(growing, ((pos / 256) + 1) * 256);
                        llama_token tok = pos % 16;
                        equivalent &= llama_decode(fixed, llama_batch_get_one(&tok, 1)) == 0;
                        equivalent &= llama_decode(growing, llama_batch_get_one(&tok, 1)) == 0;
                        auto * a = llama_get_logits(fixed); auto * b = llama_get_logits(growing);
                        for (int j = 0; j < 16 && equivalent; ++j)
                            equivalent &= std::isfinite(a[j]) && std::isfinite(b[j]) && std::abs(a[j] - b[j]) < 1e-5f;
                        if (pos == 127) {
                            const auto saved = state(growing);
                            equivalent &= llama_set_n_ctx_allocated(growing, 512);
                            equivalent &= state(growing) == saved;
                            equivalent &= llama_set_n_ctx_allocated(growing, 256);
                            equivalent &= state(growing) == saved;
                        }
                    }
                    check(equivalent, "continuation matches fixed allocation across generation boundaries");
                    const auto saved = state(growing);
                    check(saved == state(fixed), "serialized KV values match fixed context");
                    check(!llama_set_n_ctx_allocated(growing, 256), "cannot release rows holding live tokens");
                    check(!llama_set_n_ctx_allocated(growing, 1025) && !llama_set_n_ctx_allocated(growing, 0), "exact maximum enforcement");
                    check(state(growing) == saved, "rejected growth preserves state");
                    auto * restored = llama_init_from_model(model, cp);
                    check(restored && llama_set_n_ctx_allocated(restored, 768) &&
                        llama_state_seq_set_data(restored, saved.data(), saved.size(), 0) == saved.size(), "restore beyond initial capacity");
                    if (restored) { check(state(restored) == saved, "restored state matches"); llama_free(restored); }
                }
                llama_free(growing); llama_free(fixed);
            }
        }
        {
            std::array<bool, 2> valid = {false, false};
            std::array<std::vector<uint8_t>, 2> concurrent_states;
            auto worker = [&](size_t index) {
                auto cp = llama_context_default_params();
                cp.n_ctx = 1024; cp.n_ctx_initial = 256; cp.n_batch = cp.n_ubatch = 64;
                cp.n_outputs_max = 1; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.n_threads = cp.n_threads_batch = 2;
                auto * ctx = llama_init_from_model(model, cp);
                if (!ctx) return;
                bool ok = true;
                std::vector<llama_token> prompt(64, 3);
                for (uint32_t pos = 0; pos < 768 && ok; pos += 64) {
                    if (pos + 64 > llama_n_ctx_allocated(ctx)) {
                        const auto saved = state(ctx);
                        llama_plan_context_capacity(ctx, pos + 256);
                        ok = state(ctx) == saved && llama_set_n_ctx_allocated(ctx, pos + 256);
                    }
                    if (ok) ok = llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size())) == 0;
                }
                if (ok && !gpu) {
                    const auto saved = state(ctx);
                    ok = llama_set_n_ctx_allocated(ctx, 1024);
                    llama_set_abort_callback(ctx, [](void *) { return true; }, nullptr);
                    llama_token tok = 5;
                    ok = ok && llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 2;
                    llama_set_abort_callback(ctx, nullptr, nullptr);
                    ok = ok && llama_state_seq_set_data(ctx, saved.data(), saved.size(), 0) == saved.size() &&
                            state(ctx) == saved && llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0;
                }
                if (ok) concurrent_states[index] = state(ctx);
                valid[index] = ok;
                llama_free(ctx);
            };
            std::thread first(worker, 0), second(worker, 1);
            first.join(); second.join();
            check(valid[0] && valid[1] && concurrent_states[0] == concurrent_states[1],
                    gpu ? "concurrent GPU growth" : "concurrent CPU growth and cancelled decode recovery");
        }
        if (gpu) {
            auto cp = llama_context_default_params();
            cp.n_ctx = 262144; cp.n_ctx_initial = 32768; cp.n_batch = 2048; cp.n_ubatch = 256;
            cp.n_outputs_max = 1; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads = cp.n_threads_batch = 2;
            auto * ctx = llama_init_from_model(model, cp);
            check(ctx != nullptr, "32K GPU benchmark context");
            if (ctx) {
                std::vector<llama_token> prompt(2048, 3);
                bool prefix_ok = true;
                for (int pos = 0; pos < 32768 && prefix_ok; pos += 2048)
                    prefix_ok = llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size())) == 0;
                check(prefix_ok, "GPU prefill fills the initial 32K backing");
                const auto prefix = state(ctx);
                for (uint32_t capacity : {32768u, 65536u, 131072u, 262144u}) {
                    const auto start = std::chrono::steady_clock::now();
                    check(llama_set_n_ctx_allocated(ctx, capacity), "32K/64K/128K/maximum mappings");
                    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    size_t compute_bytes = 0;
                    for (const auto & item : llama_get_memory_breakdown(ctx)) compute_bytes += item.second.compute;
                    fprintf(stderr, "live-kv-benchmark flash=on capacity=%u committed=%zu compute=%zu growth_ms=%.3f\n",
                            capacity, cache_bytes(ctx), compute_bytes, ms);
                    check(state(ctx) == prefix, "GPU benchmark growth retains exact KV values");
                }
                llama_token tok = 5;
                check(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0, "GPU generation beyond 32K");
                const auto large_state = state(ctx);
                auto * restored = llama_init_from_model(model, cp);
                check(restored && llama_set_n_ctx_allocated(restored, 65536) &&
                    llama_state_seq_set_data(restored, large_state.data(), large_state.size(), 0) == large_state.size(),
                    "GPU snapshot restoration beyond 32K");
                if (restored) {
                    check(state(restored) == large_state, "large GPU restore retains KV values");
                    check(llama_decode(ctx, llama_batch_get_one(&tok, 1)) == 0 &&
                        llama_decode(restored, llama_batch_get_one(&tok, 1)) == 0, "large restored GPU continuation");
                    bool equivalent = true;
                    for (int i = 0; i < 16; ++i)
                        equivalent &= std::abs(llama_get_logits(ctx)[i] - llama_get_logits(restored)[i]) < 1e-5f;
                    check(equivalent, "large restored GPU logits match");
                    llama_free(restored);
                }
                llama_free(ctx);
            }
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            ctx = llama_init_from_model(model, cp);
            check(ctx != nullptr, "32K transposed GPU benchmark context");
            if (ctx) {
                const auto initial_bytes = cache_bytes(ctx);
                for (uint32_t capacity : {32768u, 65536u, 131072u, 262144u}) {
                    const auto start = std::chrono::steady_clock::now();
                    check(llama_set_n_ctx_allocated(ctx, capacity), "transposed 32K/64K/128K/maximum mappings");
                    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    size_t compute_bytes = 0;
                    for (const auto & item : llama_get_memory_breakdown(ctx)) compute_bytes += item.second.compute;
                    fprintf(stderr, "live-kv-benchmark flash=off capacity=%u committed=%zu compute=%zu growth_ms=%.3f\n",
                            capacity, cache_bytes(ctx), compute_bytes, ms);
                }
                check(initial_bytes < cache_bytes(ctx), "large transposed GPU cache saves backing despite page rounding");
                llama_free(ctx);
            }
        }
        llama_model_free(model);
    }
    gguf_free(meta); ggml_free(tensors);
    return {pass, total};
}

int main(int argc, char ** argv) {
    if (argc > 2) {
        print_usage();
        return 1;
    }

    std::random_device rd;
    const unsigned int seed = argc < 2 ? rd() : std::stoi(argv[1]);

    // Initialize ggml backends early so the prints aren't interleaved with the test results:
    ggml_backend_dev_count();
    fprintf(stderr, "\n");

    int npass = 0;
    int ntest = 0;
    {
        auto result = test_attention_training();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_l2_norm_gradients();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_sparse_loss();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_quantized_expert_gradients();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_gdn_parallel_gradients();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_routing_gradients();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_adapter_buffer();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_concat_gradients();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_graph_allocator_metadata();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_qwen_training();
        npass += result.first;
        ntest += result.second;
    }
    {
        auto result = test_expert_parts();
        auto planned = test_memory_plan();
        auto growing = test_live_kv_capacity();
        result.first += growing.first;
        result.second += growing.second;
        result.first += planned.first;
        result.second += planned.second;
        npass += result.first;
        ntest += result.second;
    }
    {
        std::pair<int, int> result = test_handcrafted_file(seed);
        npass += result.first;
        ntest += result.second;
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        for (bool only_meta : {true, false}) {
            std::pair<int, int> result = test_roundtrip(dev, seed, only_meta, ROUNDTRIP_READ_MODE_FILE);
            npass += result.first;
            ntest += result.second;
        }
        {
            std::pair<int, int> result = test_roundtrip(dev, seed, /*only_meta=*/false, ROUNDTRIP_READ_MODE_FILE_OFFSET);
            npass += result.first;
            ntest += result.second;
        }
        {
            std::pair<int, int> result = test_roundtrip(dev, seed, /*only_meta=*/false, ROUNDTRIP_READ_MODE_BUFFER);
            npass += result.first;
            ntest += result.second;
        }
        {
            std::pair<int, int> result = test_roundtrip(dev, seed, /*only_meta=*/false, ROUNDTRIP_READ_MODE_CALLBACK);
            npass += result.first;
            ntest += result.second;
        }

        {
            std::pair<int, int> result = test_gguf_set_kv(dev, seed);
            npass += result.first;
            ntest += result.second;
        }
    }

    printf("%d/%d tests passed\n", npass, ntest);
    if (npass != ntest) {
        printf("\033[1;31mFAIL\033[0m\n");
        return 1;
    }
    printf("\033[1;32mOK\033[0m\n");
    return 0;
}
