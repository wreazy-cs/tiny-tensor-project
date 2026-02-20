#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef enum { DTYPE_FLOAT32, DTYPE_FLOAT16, DTYPE_INT8 } DataType;

typedef union {
    float    *f32;
    uint16_t *f16;
    int8_t   *q8;
} TensorData;

typedef struct {
    TensorData data;
    DataType   dtype;
    int        rows, cols, size;
    float      scale;
    int8_t     zero_point;
} Tensor;

uint16_t float_to_half(float value) {
    uint32_t f = *(uint32_t *)&value;
    uint16_t sign = (f >> 16) & 0x8000;
    int exponent = ((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = f & 0x7FFFFF;
    if (exponent <= 0)  return sign;
    if (exponent >= 31) return sign | 0x7C00;
    return sign | (exponent << 10) | (mantissa >> 13);
}

float half_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x03FF;
    if (exponent == 0) { float r = 0.0f; *(uint32_t *)&r = sign; return r; }
    exponent = exponent - 15 + 127;
    uint32_t f = sign | (exponent << 23) | (mantissa << 13);
    return *(float *)&f;
}

void compute_quant_params(const float *data, int size, float *scale, int8_t *zero_point) {
    float min_val = data[0], max_val = data[0];
    for (int i = 1; i < size; i++) {
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }
    *scale = (max_val - min_val) / 255.0f;
    if (*scale == 0) *scale = 1.0f;
    *zero_point = (int8_t)(-128 - roundf(min_val / (*scale)));
}

int8_t quantize_value(float x, float scale, int8_t zero_point) {
    int32_t q = (int32_t)roundf(x / scale) + zero_point;
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    return (int8_t)q;
}

float dequantize_value(int8_t q, float scale, int8_t zero_point) {
    return (q - zero_point) * scale;
}

Tensor tensor_create(int rows, int cols, DataType dtype) {
    Tensor t = { .rows = rows, .cols = cols, .size = rows * cols, .dtype = dtype, .scale = 1.0f, .zero_point = 0 };
    switch (dtype) {
        case DTYPE_FLOAT32: t.data.f32 = (float *)calloc(t.size, sizeof(float)); break;
        case DTYPE_FLOAT16: t.data.f16 = (uint16_t *)calloc(t.size, sizeof(uint16_t)); break;
        case DTYPE_INT8:    t.data.q8  = (int8_t *)calloc(t.size, sizeof(int8_t)); break;
    }
    return t;
}

void tensor_free(Tensor *t) {
    switch (t->dtype) {
        case DTYPE_FLOAT32: free(t->data.f32); break;
        case DTYPE_FLOAT16: free(t->data.f16); break;
        case DTYPE_INT8:    free(t->data.q8);  break;
    }
}

void tensor_load_f32(Tensor *t, const float *src) {
    switch (t->dtype) {
        case DTYPE_FLOAT32:
            memcpy(t->data.f32, src, t->size * sizeof(float));
            break;
        case DTYPE_FLOAT16:
            for (int i = 0; i < t->size; i++) t->data.f16[i] = float_to_half(src[i]);
            break;
        case DTYPE_INT8:
            compute_quant_params(src, t->size, &t->scale, &t->zero_point);
            for (int i = 0; i < t->size; i++) t->data.q8[i] = quantize_value(src[i], t->scale, t->zero_point);
            break;
    }
}

float tensor_get_f32(const Tensor *t, int index) {
    switch (t->dtype) {
        case DTYPE_FLOAT32: return t->data.f32[index];
        case DTYPE_FLOAT16: return half_to_float(t->data.f16[index]);
        case DTYPE_INT8:    return dequantize_value(t->data.q8[index], t->scale, t->zero_point);
    }
    return 0.0f;
}

int tensor_memory_bytes(const Tensor *t) {
    switch (t->dtype) {
        case DTYPE_FLOAT32: return t->size * 4;
        case DTYPE_FLOAT16: return t->size * 2;
        case DTYPE_INT8:    return t->size * 1;
    }
    return 0;
}

const char *dtype_name(DataType d) {
    if (d == DTYPE_FLOAT32) return "FLOAT32";
    if (d == DTYPE_FLOAT16) return "FLOAT16";
    return "INT8";
}

void tensor_print(const Tensor *t, const char *name) {
    printf("\n[%s] Tip: %s | Boyut: %dx%d | Bellek: %d byte\n",
           name, dtype_name(t->dtype), t->rows, t->cols, tensor_memory_bytes(t));
    for (int i = 0; i < t->rows; i++) {
        printf("  | ");
        for (int j = 0; j < t->cols; j++)
            printf("%8.4f ", tensor_get_f32(t, i * t->cols + j));
        printf("|\n");
    }
}

Tensor tensor_convert(const Tensor *src, DataType new_dtype) {
    float *temp = (float *)malloc(src->size * sizeof(float));
    for (int i = 0; i < src->size; i++) temp[i] = tensor_get_f32(src, i);
    Tensor dst = tensor_create(src->rows, src->cols, new_dtype);
    tensor_load_f32(&dst, temp);
    free(temp);
    return dst;
}

Tensor tensor_matmul(const Tensor *a, const Tensor *b) {
    Tensor c = tensor_create(a->rows, b->cols, DTYPE_FLOAT32);
    for (int i = 0; i < a->rows; i++)
        for (int j = 0; j < b->cols; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a->cols; k++)
                sum += tensor_get_f32(a, i * a->cols + k) * tensor_get_f32(b, k * b->cols + j);
            c.data.f32[i * c.cols + j] = sum;
        }
    return c;
}

void print_quantization_error(const Tensor *original, const Tensor *quantized) {
    float max_err = 0, total_err = 0;
    for (int i = 0; i < original->size; i++) {
        float err = fabsf(tensor_get_f32(original, i) - tensor_get_f32(quantized, i));
        total_err += err;
        if (err > max_err) max_err = err;
    }
    printf("  Ortalama hata: %.6f\n", total_err / original->size);
    printf("  Maksimum hata: %.6f\n", max_err);
}

int main(void) {
    printf("============================================\n");
    printf("  TinyTensor - Mikrodenetleyici Tensor Demo\n");
    printf("============================================\n");

    float weights[] = { 0.5f, -0.3f, 0.8f, -0.1f, 0.9f, -0.6f, 0.4f, -0.7f, 0.2f };
    float input[]   = { 1.0f, 0.5f, -0.5f, 0.3f, -0.8f, 0.7f, -0.2f, 0.6f, 0.1f };

    printf("\n--- 1. Tensor Olusturma ---\n");
    Tensor w_f32 = tensor_create(3, 3, DTYPE_FLOAT32);
    tensor_load_f32(&w_f32, weights);
    tensor_print(&w_f32, "Agirliklar (F32)");

    Tensor x_f32 = tensor_create(3, 3, DTYPE_FLOAT32);
    tensor_load_f32(&x_f32, input);
    tensor_print(&x_f32, "Giris (F32)");

    printf("\n--- 2. Tip Donusumleri ---\n");
    Tensor w_f16 = tensor_convert(&w_f32, DTYPE_FLOAT16);
    tensor_print(&w_f16, "Agirliklar (F16)");

    Tensor w_q8 = tensor_convert(&w_f32, DTYPE_INT8);
    tensor_print(&w_q8, "Agirliklar (INT8)");
    printf("  Scale: %.6f, Zero Point: %d\n", w_q8.scale, w_q8.zero_point);

    printf("\n--- 3. Bellek Karsilastirmasi ---\n");
    printf("  FLOAT32 : %d byte\n", tensor_memory_bytes(&w_f32));
    printf("  FLOAT16 : %d byte (%%50 tasarruf)\n", tensor_memory_bytes(&w_f16));
    printf("  INT8    : %d byte (%%75 tasarruf)\n", tensor_memory_bytes(&w_q8));

    printf("\n--- 4. Quantization Hata Analizi ---\n");
    printf("\n  FLOAT32 -> FLOAT16:\n");
    print_quantization_error(&w_f32, &w_f16);
    printf("\n  FLOAT32 -> INT8:\n");
    print_quantization_error(&w_f32, &w_q8);

    printf("\n--- 5. Matris Carpimi ---\n");
    Tensor result_f32 = tensor_matmul(&w_f32, &x_f32);
    tensor_print(&result_f32, "Sonuc (F32 x F32)");

    Tensor x_q8 = tensor_convert(&x_f32, DTYPE_INT8);
    Tensor result_q8 = tensor_matmul(&w_q8, &x_q8);
    tensor_print(&result_q8, "Sonuc (Q8 x Q8)");

    printf("\n  Carpim Farki (F32 vs Q8):\n");
    print_quantization_error(&result_f32, &result_q8);

    printf("\n--- 6. Buyuk Tensor (64x64) ---\n");
    float *big_data = (float *)malloc(4096 * sizeof(float));
    for (int i = 0; i < 4096; i++) big_data[i] = ((float)(i % 200) - 100.0f) / 100.0f;

    Tensor big_f32 = tensor_create(64, 64, DTYPE_FLOAT32);
    tensor_load_f32(&big_f32, big_data);
    Tensor big_f16 = tensor_convert(&big_f32, DTYPE_FLOAT16);
    Tensor big_q8  = tensor_convert(&big_f32, DTYPE_INT8);

    printf("  FLOAT32 : %d byte (%d KB)\n", tensor_memory_bytes(&big_f32), tensor_memory_bytes(&big_f32) / 1024);
    printf("  FLOAT16 : %d byte (%d KB)\n", tensor_memory_bytes(&big_f16), tensor_memory_bytes(&big_f16) / 1024);
    printf("  INT8    : %d byte (%d KB)\n", tensor_memory_bytes(&big_q8),  tensor_memory_bytes(&big_q8) / 1024);
    printf("\n  Arduino UNO (2KB RAM): F32=%s, F16=%s, INT8=%s\n",
           tensor_memory_bytes(&big_f32) <= 2048 ? "SIGAR" : "SIGMAZ",
           tensor_memory_bytes(&big_f16) <= 2048 ? "SIGAR" : "SIGMAZ",
           tensor_memory_bytes(&big_q8)  <= 2048 ? "SIGAR" : "SIGMAZ");

    tensor_free(&w_f32); tensor_free(&w_f16); tensor_free(&w_q8);
    tensor_free(&x_f32); tensor_free(&x_q8);
    tensor_free(&result_f32); tensor_free(&result_q8);
    tensor_free(&big_f32); tensor_free(&big_f16); tensor_free(&big_q8);
    free(big_data);

    printf("\n  Tum bellek serbest birakildi. Bitis.\n");
    return 0;
}
