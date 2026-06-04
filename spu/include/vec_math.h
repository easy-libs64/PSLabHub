#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <string.h>
#include <simdmath.h>

vec_uchar16 mask1 = (vec_uchar16){
    8,9,10,11, 12,13,14,15, // Берем элементы 2 и 3 (байты 8-15)
    0,1,2,3,   4,5,6,7      // Берем элементы 0 и 1 (байты 0-7)
};

// Маска (1,0,1,0) в байтах
vec_uchar16 mask2 = (vec_uchar16){
    4,5,6,7,   0,1,2,3,     // Берем элементы 1 и 0
    4,5,6,7,   0,1,2,3      // Дублируем элементы 1 и 0
};

inline float expf(float x) {
    vec_float4 v = spu_splats(x);
	//vec_float4 v_res = expf4(v);
    
    return 0;
}


inline float tanhf(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    
    // Формула: tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
    float exp_2x = expf(2.0f * x);
    return (exp_2x - 1.0f) / (exp_2x + 1.0f);
}


#define MAX_FUNC_COUNT 4

typedef float (*activationFunction)(float);




float Linear(float x){return x;}
float ReLu(float x){return x>0 ?  x : 0;}
float Sigmoid(float x){return 1.0f / (1.0f + expf(-x));}
float Tanh(float x){return tanhf(x);}

float dLinear(float x){return 1;}
float dReLu(float x){return x>0 ?  1 : 0;}
float dSigmoid(float x){return Sigmoid(x)*(1 - Sigmoid(x));}
float dTanh(float x){return 1 - tanhf(x)*tanhf(x);}

const activationFunction activateFuncTable[MAX_FUNC_COUNT] = {
	Linear,
	ReLu,
	Sigmoid,
	Tanh,
};

const activationFunction dFuncTable[MAX_FUNC_COUNT] = {
	dLinear,
	dReLu,
	dSigmoid,
	dTanh,
};


void vec_multiply(const float* a, const float* b, float* dest, uint64_t len)
{
	uint64_t vec_count = len >> 2; // devide by 4;
	vec_float4 *va = (vec_float4*) a;
	vec_float4 *vb = (vec_float4*) b;
	vec_float4 *vd = (vec_float4*) dest;

	uint64_t i = 0;
	for(; i+3 < vec_count; i+=4)
	{
		vd[i] = spu_mul(va[i], vb[i]);
		vd[i+1] = spu_mul(va[i+1], vb[i+1]);
		vd[i+2] = spu_mul(va[i+2], vb[i+2]);
		vd[i+3] = spu_mul(va[i+3], vb[i+3]);
	}
	// 2. ДОБОР ОДИНОЧНЫХ ВЕКТОРОВ (подходит для случая len=5)
	for(; i < vec_count; ++i)
    {
        vd[i] = spu_mul(va[i], vb[i]);
    }


	uint64_t elems_processed = vec_count << 2; //mul by 4
	for(i = elems_processed; i < len; ++i)
	{
		dest[i] = a[i] * b[i];
	}
}

void vec_multiply_scalar(const float* a, const float b, float* dest, uint64_t len)
{
	uint64_t vec_count = len >> 2; // devide by 4;
	vec_float4 *va = (vec_float4*) a;
	vec_float4 vb = spu_splats(b);
	vec_float4 *vd = (vec_float4*) dest;

	uint64_t i = 0;
	for(; i+3 < vec_count; i+=4)
	{
		vd[i] = spu_mul(va[i], vb);
		vd[i+1] = spu_mul(va[i+1], vb);
		vd[i+2] = spu_mul(va[i+2], vb);
		vd[i+3] = spu_mul(va[i+3], vb);
	}
	// 2. ДОБОР ОДИНОЧНЫХ ВЕКТОРОВ (подходит для случая len=5)
	for(; i < vec_count; ++i)
    {
        vd[i] = spu_mul(va[i], vb);
    }


	uint64_t elems_processed = vec_count << 2; //mul by 4
	for(i = elems_processed; i < len; ++i)
	{
		dest[i] = a[i] * b;
	}
}

void vec_multiply_func(const float* z, uint16_t func_type, float* dest, uint64_t len)
{
	activationFunction activate = activateFuncTable[func_type];
	for(uint64_t i = 0; i < len; ++i)
	{
		dest[i] = activate(z[i]);
	}
}

void vec_multiply_dfunc(const float* z, uint16_t dfunc_type, float* dest, uint64_t len)
{
	activationFunction dF = dFuncTable[dfunc_type];
	for(uint64_t i = 0; i < len; ++i)
	{
		dest[i] = dF(z[i]);
	}
}

void vec_multiply_scalar_accum(const float* a, const float b, float* dest, uint64_t len)
{
	uint64_t vec_count = len >> 2; // devide by 4;
	vec_float4 *va = (vec_float4*) a;
	vec_float4 vb = spu_splats(b);
	vec_float4 *vd = (vec_float4*) dest;

	uint64_t i = 0;
	for(; i+3 < vec_count; i+=4)
	{
		vd[i] = spu_madd(va[i], vb, vd[i]);
		vd[i+1] = spu_madd(va[i+1], vb, vd[i+1]);
		vd[i+2] = spu_madd(va[i+2], vb, vd[i+2]);
		vd[i+3] = spu_madd(va[i+3], vb, vd[i+3]);
	}
	// 2. ДОБОР ОДИНОЧНЫХ ВЕКТОРОВ (подходит для случая len=5)
	for(; i < vec_count; ++i)
    {
        vd[i] = spu_madd(va[i], vb, vd[i]);
    }


	uint64_t elems_processed = vec_count << 2; //mul by 4
	for(i = elems_processed; i < len; ++i)
	{
		dest[i] += a[i] * b;
	}
}

void vec_add(const float* a, const float* b, float* dest, uint64_t len)
{
	uint64_t vec_count = len >> 2; // devide by 4;
	vec_float4 *va = (vec_float4*) a;
	vec_float4 *vb = (vec_float4*) b;
	vec_float4 *vd = (vec_float4*) dest;

	uint64_t i = 0;
	for(i = 0; i+3 < vec_count; i+=4)
	{
		vd[i] = spu_add(va[i], vb[i]);
		vd[i+1] = spu_add(va[i+1], vb[i+1]);
		vd[i+2] = spu_add(va[i+2], vb[i+2]);
		vd[i+3] = spu_add(va[i+3], vb[i+3]);
	}
	// 2. ДОБОР ОДИНОЧНЫХ ВЕКТОРОВ (подходит для случая len=5)
	for(; i < vec_count; ++i)
    {
        vd[i] = spu_add(va[i], vb[i]);
    }


	uint64_t elems_processed = vec_count << 2; //mul by 4
	for(i = elems_processed; i < len; ++i)
	{
		dest[i] = a[i] + b[i];
	}
}

void vec_sub(const float* a, const float* b, float* dest, uint64_t len)
{
	uint64_t vec_count = len >> 2; // devide by 4;
	vec_float4 *va = (vec_float4*) a;
	vec_float4 *vb = (vec_float4*) b;
	vec_float4 *vd = (vec_float4*) dest;

	uint64_t i = 0;
	for(; i+3 < vec_count; i+=4)
	{
		vd[i] = spu_sub(va[i], vb[i]);
		vd[i+1] = spu_sub(va[i+1], vb[i+1]);
		vd[i+2] = spu_sub(va[i+2], vb[i+2]);
		vd[i+3] = spu_sub(va[i+3], vb[i+3]);
	}
	// 2. ДОБОР ОДИНОЧНЫХ ВЕКТОРОВ (подходит для случая len=5)
	for(; i < vec_count; ++i)
    {
        vd[i] = spu_sub(va[i], vb[i]);
    }


	uint64_t elems_processed = vec_count << 2; //mul by 4
	for(i = elems_processed; i < len; ++i)
	{
		dest[i] = a[i] - b[i];
	}
}

float dot_multiply(const float* a, const float* b, uint64_t len)
{
	float result;
	uint64_t vec_count = len >> 2; // devide by 4;
	vec_float4 *va = (vec_float4*) a;
	vec_float4 *vb = (vec_float4*) b;
	
	vec_float4 accum_0 = {0, 0, 0, 0};
	vec_float4 accum_1 = {0, 0, 0, 0};
	vec_float4 accum_2 = {0, 0, 0, 0};
	vec_float4 accum_3 = {0, 0, 0, 0};

	uint64_t i = 0;
	for(; i+3 < vec_count; i+=4)
	{
		accum_0 = spu_madd(va[i], vb[i], accum_0);
		accum_1 = spu_madd(va[i+1], vb[i+1], accum_1);
		accum_2 = spu_madd(va[i+2], vb[i+2], accum_2);
		accum_3 = spu_madd(va[i+3], vb[i+3], accum_3);
	}

	 // 2. ДОБОР ОДИНОЧНЫХ ВЕКТОРОВ (подходит для случая len=5)
	for(; i < vec_count; ++i)
    {
        accum_0 = spu_madd(va[i], vb[i], accum_0);
    }

	/// summing accs:

	vec_float4 accum = spu_add(spu_add(accum_0, accum_1), spu_add(accum_2, accum_3));

	/// summing the elements:

	vec_float4 p = spu_add(accum, spu_shuffle(accum, accum, mask1));
	vec_float4 r = spu_add(p, spu_shuffle(p, p, mask2));
	
	result = spu_extract(r, 0);

	uint64_t elems_processed = vec_count << 2; //mul by 4
	for(i = elems_processed; i < len; ++i)
	{
		result += a[i] * b[i];
	}
	return result;

}

void matrix_vec_multiply(const float* W, const float* b, float* dest, uint64_t W_row_size, uint64_t W_row_count, uint64_t b_size)
{
	uint64_t row_offset = 0;
	for(uint64_t i = 0; i < W_row_count; ++i)
	{
		row_offset = i * W_row_size;
		dest[i] = dot_multiply(W + row_offset, b, b_size);
	}
}

void matrix_T_vec_multiply(const float* W, const float* b, float* dest, uint64_t W_row_size, uint64_t W_row_count, uint64_t b_size)
{
	memset(dest, 0, b_size * sizeof(float));/// clear dest from old vals
	uint64_t row_offset = 0;
	for(uint64_t i = 0; i < W_row_count; ++i)
	{
		row_offset = i * W_row_size;
		vec_multiply_scalar_accum(W + row_offset, b[i], dest, b_size);
	}
}

///memset 0 necessary!
uint8_t vec_outer_multiply_accum(const float* a, const float* b, float* W_dest, 
							     uint64_t W_row_size, uint64_t W_row_count,
							     uint64_t a_size, uint64_t b_size)
{
	if(W_row_size != b_size || W_row_count != a_size) return 1;

	uint64_t row_offset = 0;
	for(uint64_t i = 0; i < W_row_count; ++i)
	{
		row_offset = i * W_row_size;
		float scalar = a[i];
		vec_multiply_scalar_accum(b, scalar, W_dest + row_offset, W_row_size);
	}
	return 0;
}