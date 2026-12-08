#define _USE_MATH_DEFINES

#include "CPyOptiXFLARERenderer_CUDA.h"
#include "Header.cuh"
#include "Utils.cuh"

#include <cuda_pipeline_primitives.h>

#include <thrust/device_vector.h>
#include <thrust/sequence.h>

// *** *** *** *** ***

__device__ int counter;

// *** *** *** *** ***

const int threads_per_block = 512;

// *** *** *** *** ***

namespace {

void CreateProfileEvents(cudaEvent_t (&events)[7]) {
	for (cudaEvent_t &event : events) {
		if (cudaEventCreate(&event) != cudaSuccess) throw 0;
	}
}

void RecordProfileEvent(cudaEvent_t event, cudaStream_t stream) {
	if (cudaEventRecord(event, stream) != cudaSuccess) throw 0;
}

double ElapsedProfileMs(cudaEvent_t start, cudaEvent_t end) {
	float elapsed_ms = 0.0f;
	if (cudaEventElapsedTime(&elapsed_ms, start, end) != cudaSuccess) throw 0;
	return elapsed_ms;
}

void DestroyProfileEvents(cudaEvent_t (&events)[7]) {
	for (cudaEvent_t event : events) cudaEventDestroy(event);
}

} // namespace

// *** *** *** *** ***

// Paper: four collision-free 2D LUT levels, two features each, plus a variable
// per-primitive descriptor and positional encoding of the view direction.
constexpr int L_P_hit_object = 4;
constexpr int T_P_hit_object = 16384;
constexpr int F_P_hit_object = 2;
constexpr int N_min_P_hit_object = 16;
constexpr int N_max_P_hit_object = 64;

constexpr int number_of_frequencies_v_world = 4;

constexpr int max_conditioning_variable_size = 96;
constexpr int fixed_encoding_size = 32;
constexpr int max_input_size = fixed_encoding_size + max_conditioning_variable_size;

// *** *** *** *** ***


// *** *** *** *** ***

template <
	int L_start, int L
> static __device__ __forceinline__ void LUTEncoding2D_CUDA_kernel(
	float2 x_frag,

	int lane_id,
	int res_int,
	int mask,
	float *features,

	half2 &b0_b1
) {



	// Paper: "LUT-Encoding". Direct row-major vertex lookup avoids hash
	// collisions while bilinear interpolation preserves continuity in (u, v).
	// Computing offsets using the exclusive prefix sum of the resolutions
	int tmp;
	int layer_size = res_int * res_int;
	int offset = layer_size;

	tmp = __shfl_up_sync(-1, offset, 1, 4);
	offset += (((lane_id & 3) >= 1) ? tmp : 0);
	tmp = __shfl_up_sync(-1, offset, 2, 4);
	offset += (((lane_id & 3) >= 2) ? tmp : 0);

	offset -= layer_size;

	// *********************************************************************************************

	x_frag = make_float2(
		__saturatef((x_frag.x + 1.0f) * 0.5f),
		__saturatef((x_frag.y + 1.0f) * 0.5f)
	);
	
	float scale = res_int - 1.0f;
	float2 x_times_res = make_float2(
		x_frag.x * scale,
		x_frag.y * scale
	);

	int max_ind = res_int - 2;
	int2 x_min = make_int2(
		min(__float2int_rd(x_times_res.x), max_ind),
		min(__float2int_rd(x_times_res.y), max_ind)
	);
	int2 x_max = make_int2(x_min.x + 1, x_min.y + 1);
	float2 x_coords = make_float2(x_times_res.x - x_min.x, x_times_res.y - x_min.y);

	// *********************************************************************************************

	int ind00 = offset + ((x_min.y * res_int) + x_min.x);
	int ind10 = offset + ((x_min.y * res_int) + x_max.x);
	int ind01 = offset + ((x_max.y * res_int) + x_min.x);
	int ind11 = offset + ((x_max.y * res_int) + x_max.x);

	// *********************************************************************************************

	float2 f00 = ((float2 *)features)[ind00];
	float2 f10 = ((float2 *)features)[ind10];
	float2 f01 = ((float2 *)features)[ind01];
	float2 f11 = ((float2 *)features)[ind11];

	// *********************************************************************************************

	float u, v;

	// *********************************************************************************************

	u = x_coords.x;
	v = 1.0f - u;

	float2 f0 = make_float2(
		__fmaf_rn(f00.x, v, f10.x * u),
		__fmaf_rn(f00.y, v, f10.y * u)
	);
	float2 f1 = make_float2(
		__fmaf_rn(f01.x, v, f11.x * u),
		__fmaf_rn(f01.y, v, f11.y * u)
	);

	// *********************************************************************************************

	u = x_coords.y;
	v = 1.0f - u;

	float2 f = make_float2(
		__fmaf_rn(f0.x, v, f1.x * u),
		__fmaf_rn(f0.y, v, f1.y * u)
	);

	// *********************************************************************************************

	b0_b1 = __float22half2_rn(f);
}

// *** *** *** *** ***

static __device__ __forceinline__ void PositionalEncoding3D(
	float x_frag,

	int warp_quarter_id, int lane_id,

	half2 &b0_b1
) {
	float2 sine_cosine;

	__sincosf(((float)M_PI) * (1 << (lane_id & 3)) * x_frag, &sine_cosine.x, &sine_cosine.y);
	b0_b1 = __float22half2_rn(sine_cosine);
}

// *** *** *** *** ***

// Paper: assemble Phi's input: LUT(u, v), gamma(d), and z_i.
static __device__ __forceinline__ void GenerateInputTensor(
	float2 P_hit_object,
	float3 v_world,

	half2 *conditioning_variable_ptr,
	int Gauss_ind,

	float *features_P_hit_object_ptr,
	int conditioning_variable_size,

	int k,
	half2 (&B)[max_input_size / 8]
) {
	int lane_id = threadIdx.x & 31;

	float b;
	float res_float;
	int mask;
	int res_int;

	int srcLane;

	// *********************************************************************************************
	// * LUT ENCODING: P_hit_object                                                               *
	// *********************************************************************************************

	b = 1.5874010519681994747517056392723;

	//res_float = -N_min_P_hit_object; // LUT ENCODING
	res_float = N_min_P_hit_object; // LUT ENCODING
	if ((lane_id & 1) == 1) res_float *= b;
	b *= b;
	if ((lane_id & 2) == 2) res_float *= b;
	// b *= b;

	mask = T_P_hit_object - 1;

	// *********************************************************************************************

	srcLane = (k << 3) + (lane_id >> 2);
	float2 uv = make_float2(
		__shfl_sync(-1, P_hit_object.x, srcLane),
		__shfl_sync(-1, P_hit_object.y, srcLane)
	);

	// *********************************************************************************************

	res_int = __float2int_rn(res_float);

	LUTEncoding2D_CUDA_kernel<0 * 4, 4>(uv, lane_id, res_int, mask, features_P_hit_object_ptr, B[0]);

	// *********************************************************************************************
	// * POSITIONAL ENCODING: v_world                                                              *
	// *********************************************************************************************

	float v_world_coord;

	srcLane = (k << 3) + (lane_id >> 2);

	v_world_coord = __shfl_sync(-1, v_world.x, srcLane);
	PositionalEncoding3D(v_world_coord, 0, lane_id, B[1]);

	v_world_coord = __shfl_sync(-1, v_world.y, srcLane);
	PositionalEncoding3D(v_world_coord, 0, lane_id, B[2]);

	v_world_coord = __shfl_sync(-1, v_world.z, srcLane);
	PositionalEncoding3D(v_world_coord, 0, lane_id, B[3]);

	// *********************************************************************************************
	// * CONDITIONING VARIABLE                                                                     *
	// *********************************************************************************************

	srcLane = (k << 3) + (lane_id >> 2);
	int Gauss_ind_shuffle = __shfl_sync(-1, Gauss_ind, srcLane);

	#pragma unroll
	for (int i = 0; i < conditioning_variable_size / 8; ++i)
		B[4 + i] = conditioning_variable_ptr[
			(Gauss_ind_shuffle * (conditioning_variable_size / 2)) + (i << 2) + (lane_id & 3)
		];
}

// *** *** *** *** ***

static __device__ __forceinline__ void Forward(
	int A1_shared,
	float *b1_shared,
	int A2_shared,
	float *b2_shared,
	int A3_shared,
	float *b3_shared,

	int k,
	int input_size,
	int input_stride,
	half2 (&B)[max_input_size / 8],
	float2 (&C)[8]
) {
	int lane_id = threadIdx.x & 31;

	int lane_mask_lo = lane_id & 15;
	int lane_mask_hi = lane_id & 16;
	int mask_swizzle = (lane_mask_lo & 7) << 4;
	int base;

	// *********************************************************************************************

	uint32_t A11, A21, A12, A22;

	// *********************************************************************************************
	// * LAYER 1                                                                                   *
	// *********************************************************************************************

	#pragma unroll
	for (int i = 0; i < 8; ++i) {
		C[i].x = b1_shared[i << 3];
		C[i].y = b1_shared[i << 3];
	}

	__syncwarp();

	// *********************************************************************************************

	#pragma unroll
	for (int j = 0; j < input_size / 8; j += 2) {
		int col = lane_mask_hi + (j << 4);
		int j_swizzled = (col & -128) | ((col ^ mask_swizzle) & 112);
		int addr = A1_shared + j_swizzled;

		#pragma unroll
		for (int i = 0; i < 8; i += 2) {
			asm volatile(
				"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
				: "=r"(A11),
				"=r"(A21),
				"=r"(A12),
				"=r"(A22)
				: "r"(addr + (i * 8 * (input_stride * 2)))
			);

			asm volatile(
				"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
				"{ %0, %1, %2, %3 }, "
				"{ %4, %5, %6, %7 }, "
				"{ %8, %9 }, "
				"{ %10, %11, %12, %13 };"
				: "=f"(C[i].x), "=f"(C[i].y), "=f"(C[i + 1].x), "=f"(C[i + 1].y)
				: "r"(A11), "r"(A21), "r"(A12), "r"(A22),
				"r"((uint32_t &)B[j]), "r"((uint32_t &)B[j + 1]),
				"f"(C[i].x), "f"(C[i].y), "f"(C[i + 1].x), "f"(C[i + 1].y)
			);
		}
	}

	// Paper: the shared auto-decoder has two 64-wide Hardswish hidden layers.
	// Hardswish
	#pragma unroll
	for (int i = 0; i < 8; i += 2) {
		C[i].x = (C[i].x * fmaxf(fminf(C[i].x + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
		C[i].y = (C[i].y * fmaxf(fminf(C[i].y + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
		C[i + 1].x = (C[i + 1].x * fmaxf(fminf(C[i + 1].x + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
		C[i + 1].y = (C[i + 1].y * fmaxf(fminf(C[i + 1].y + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
	}

	// *********************************************************************************************
	// * LAYER 2                                                                                   *
	// *********************************************************************************************

	#pragma unroll
	for (int j = 0; j < 8; ++j)
		asm volatile (
			"movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
			: "=r"((uint32_t &)B[j]) 
			: "r" (__half22uint32_t(__float22half2_rn(C[j])))
		);

	// *********************************************************************************************

	#pragma unroll
	for (int i = 0; i < 8; ++i) {
		C[i].x = b2_shared[i << 3];
		C[i].y = b2_shared[i << 3];
	}

	__syncwarp();

	// *********************************************************************************************

	#pragma unroll
	for (int j = 0; j < 8; j += 2) {
		int col = lane_mask_hi + (j << 4);
		int j_swizzled = (col & -128) | ((col ^ mask_swizzle) & 112);
		int addr = A2_shared + j_swizzled;

		#pragma unroll
		for (int i = 0; i < 8; i += 2) {
			asm volatile(
				"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
				: "=r"(A11),
				"=r"(A21),
				"=r"(A12),
				"=r"(A22)
				: "r"(addr + (i * 8 * (64 * 2)))
			);

			asm volatile(
				"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
				"{ %0, %1, %2, %3 }, "
				"{ %4, %5, %6, %7 }, "
				"{ %8, %9 }, "
				"{ %10, %11, %12, %13 };"
				: "=f"(C[i].x), "=f"(C[i].y), "=f"(C[i + 1].x), "=f"(C[i + 1].y)
				: "r"(A11), "r"(A21), "r"(A12), "r"(A22),
				"r"((uint32_t &)B[j]), "r"((uint32_t &)B[j + 1]),
				"f"(C[i].x), "f"(C[i].y), "f"(C[i + 1].x), "f"(C[i + 1].y)
			);
		}
	}

	// Hardswish
	#pragma unroll
	for (int i = 0; i < 8; i += 2) {
		C[i].x = (C[i].x * fmaxf(fminf(C[i].x + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
		C[i].y = (C[i].y * fmaxf(fminf(C[i].y + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
		C[i + 1].x = (C[i + 1].x * fmaxf(fminf(C[i + 1].x + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
		C[i + 1].y = (C[i + 1].y * fmaxf(fminf(C[i + 1].y + 3.0f, 6.0f), 0.0f)) * (1.0f / 6.0f);
	}

	// *********************************************************************************************
	// * LAYER 3                                                                                   *
	// *********************************************************************************************

	#pragma unroll
	for (int j = 0; j < 8; ++j)
		asm volatile (
			"movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
			: "=r"((uint32_t &)B[j]) 
			: "r" (__half22uint32_t(__float22half2_rn(C[j])))
		);

	// *********************************************************************************************

	#pragma unroll
	for (int i = 0; i < 2; ++i) {
		C[i].x = b3_shared[i << 3];
		C[i].y = b3_shared[i << 3];
	}

	__syncwarp();

	// *********************************************************************************************

	#pragma unroll
	for (int j = 0; j < 8; j += 2) {
		int col = lane_mask_hi + (j << 4);
		int j_swizzled = (col & -128) | ((col ^ mask_swizzle) & 112);
		int addr = A3_shared + j_swizzled;

		#pragma unroll
		for (int i = 0; i < 2; i += 2) {
			asm volatile(
				"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
				: "=r"(A11),
				"=r"(A21),
				"=r"(A12),
				"=r"(A22)
				: "r"(addr + (i * 8 * (64 * 2)))
			);

			asm volatile(
				"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
				"{ %0, %1, %2, %3 }, "
				"{ %4, %5, %6, %7 }, "
				"{ %8, %9 }, "
				"{ %10, %11, %12, %13 };"
				: "=f"(C[i].x), "=f"(C[i].y), "=f"(C[i + 1].x), "=f"(C[i + 1].y)
				: "r"(A11), "r"(A21), "r"(A12), "r"(A22),
				"r"((uint32_t &)B[j]), "r"((uint32_t &)B[j + 1]),
				"f"(C[i].x), "f"(C[i].y), "f"(C[i + 1].x), "f"(C[i + 1].y)
			);
		}
	}
}

// *** *** *** *** ***

static __global__ void __launch_bounds__(threads_per_block, 1) Forward_inference_CUDA_kernel(
	half2 *conditioning_variable_ptr,
	float *features_P_hit_object_ptr,
	int conditioning_variable_size,

	half *A1_ptr,
	float *b1_ptr,
	half *A2_ptr,
	float *b2_ptr,
	half *A3_ptr,
	float *b3_ptr,

	float3 *O_ptr,
	float3 *v_ptr,
	int *ray_indices,
	float *t_hit_ptr,
	int *indices_hit_ptr,
	float *t_min_ptr,
	float *T_ptr,
	int *is_active_ptr,
	float3 *bitmap_ptr,
	float3 *normal_ptr,
	float *alpha_ptr,
	float *expected_depth_numerator_ptr,

	int number_of_rays,

	float3 bg_color,

	float3 *m_ptr,
	float2 *s_ptr,
	float4 *q_ptr,
	float4 *RGBA_ptr,
	float *kappa_ptr,

	float T_threshold,
	bool learned_opacity_enabled,
	float learned_opacity_weight,
	float learned_color_weight,
	bool bounded_residual_color_enabled,
	float3 *override_colors,
	const float4 *appearance_ptr, // [number_of_Gaussians x 4] or nullptr; see SetAppearanceCorrection
	const float4 *piecewise_ptr // [number_of_Gaussians x 8] or nullptr; see SetPiecewiseCorrection
) {
	extern __shared__ char scratchpad[];
	const int input_size = fixed_encoding_size + conditioning_variable_size;
	const int input_stride = ((input_size + 63) / 64) * 64;

	half *A1_shared = (half *)scratchpad;
	float *b1_shared = (float *)(A1_shared + (64 * input_stride));
	half *A2_shared = (half *)(b1_shared + 64);
	float *b2_shared = (float *)(A2_shared + (64 * 64));
	half *A3_shared = (half *)(b2_shared + 64);
	float *b3_shared = (float *)(A3_shared + (16 * 64));
	float *features_shared = (float *)(b3_shared + 16);

	// *********************************************************************************************

	int lane_id = threadIdx.x & 31;

	int lane_mask_lo = lane_id & 15;
	int lane_mask_hi = lane_id & 16;
	int mask_swizzle = (lane_mask_lo & 7) << 4;

	// *********************************************************************************************
	
	/*__shared__ half A1_shared[64 * 128];
	__shared__ float b1_shared[64];
	__shared__ half A2_shared[64 * 64];
	__shared__ float b2_shared[64];
	__shared__ half A3_shared[16 * 64];
	__shared__ float b3_shared[16];*/

	// *********************************************************************************************

	int size = 64 * input_size;

	#pragma unroll
	for (int i = threadIdx.x << 3; i < size; i += (threads_per_block * 8)) {
		int row = i / input_size;
		int col = i - (row * input_size);
		int col_swizzled = (col & -64) | ((((col & 63) >> 3) ^ (row & 7)) << 3);

		__pipeline_memcpy_async(&A1_shared[(row * input_stride) + col_swizzled], &A1_ptr[i], 16);
	}

	__pipeline_commit();

	// *********************************************************************************************

	size = 64;

	#pragma unroll
	for (int i = threadIdx.x << 2; i < size; i += (threads_per_block * 4))
		__pipeline_memcpy_async(&b1_shared[i], &b1_ptr[i], 16);

	__pipeline_commit();

	// *********************************************************************************************

	size = 64 * 64;

	#pragma unroll
	for (int i = threadIdx.x << 3; i < size; i += (threads_per_block * 8)) {
		int row = i / 64;
		int col = i - (row * 64);
		int col_swizzled = ((col >> 3) ^ (row & 7)) << 3;

		__pipeline_memcpy_async(&A2_shared[(row * 64) + col_swizzled], &A2_ptr[i], 16);
	}

	__pipeline_commit();

	// *********************************************************************************************

	size = 64;

	#pragma unroll
	for (int i = threadIdx.x << 2; i < size; i += (threads_per_block * 4))
		__pipeline_memcpy_async(&b2_shared[i], &b2_ptr[i], 16);

	__pipeline_commit();

	// *********************************************************************************************

	size = 16 * 64;

	#pragma unroll
	for (int i = threadIdx.x << 3; i < size; i += (threads_per_block * 8)) {
		int row = i / 64;
		int col = i - (row * 64);
		int col_swizzled = ((col >> 3) ^ (row & 7)) << 3;

		__pipeline_memcpy_async(&A3_shared[(row * 64) + col_swizzled], &A3_ptr[i], 16);
	}

	__pipeline_commit();

	// *********************************************************************************************

	size = 16;

	#pragma unroll
	for (int i = threadIdx.x << 2; i < size; i += (threads_per_block * 4))
		__pipeline_memcpy_async(&b3_shared[i], &b3_ptr[i], 16);

	__pipeline_commit();

	// *********************************************************************************************

	const int feature_count = ((16 * 16) + (25 * 25) + (40 * 40) + (64 * 64)) * 2;
	size = feature_count & -4;

	#pragma unroll
	for (int i = threadIdx.x << 2; i < size; i += (threads_per_block * 4))
		__pipeline_memcpy_async(&features_shared[i], &features_P_hit_object_ptr[i], 16);
	if (threadIdx.x < feature_count - size)
		features_shared[size + threadIdx.x] = features_P_hit_object_ptr[size + threadIdx.x];

	__pipeline_commit();

	// *********************************************************************************************

	int A1_shared_int = (int)__cvta_generic_to_shared(A1_shared) + (lane_mask_lo * (input_stride * 2));
	b1_shared += (lane_id >> 2);
	int A2_shared_int = (int)__cvta_generic_to_shared(A2_shared) + (lane_mask_lo * (64 * 2));
	b2_shared += (lane_id >> 2);
	int A3_shared_int = (int)__cvta_generic_to_shared(A3_shared) + (lane_mask_lo * (64 * 2));
	b3_shared += (lane_id >> 2);

	// *********************************************************************************************

	__pipeline_wait_prior(0);
	__syncthreads();

	// *********************************************************************************************

	while (true) {
		int tid_start;
		if ((threadIdx.x & 31) == 0)
			tid_start = atomicAdd(&counter, 32);
		tid_start = __shfl_sync(-1, tid_start, 0);
		if (tid_start >= number_of_rays) return;

		int tid = tid_start + (threadIdx.x & 31);
		int tid_clamped = (tid >= number_of_rays) ? number_of_rays - 1 : tid;

		// *****************************************************************************************

		int pixel_ind = ray_indices[tid_clamped];

		float3 O = O_ptr[pixel_ind];
		float3 v = v_ptr[pixel_ind];

		// *****************************************************************************************

		float T = T_ptr[pixel_ind];
		float3 RGB_aggregated = bitmap_ptr[pixel_ind];
		float3 normal_aggregated = normal_ptr ? normal_ptr[pixel_ind] : make_float3(0.0f, 0.0f, 0.0f);
		float expected_depth_numerator = expected_depth_numerator_ptr ? expected_depth_numerator_ptr[pixel_ind] : 0.0f;

		// *****************************************************************************************

		int ind;
		float t_hit;

		// *****************************************************************************************

		#pragma unroll
		for (int i = 0; i < 16; ++i) {
			ind = __ldcs(indices_hit_ptr + tid_clamped + (i * number_of_rays));
			t_hit = __ldcs(t_hit_ptr + tid_clamped + (i * number_of_rays));

			int ind_clamped = (ind == -1) ? 0 : ind;

			// *************************************************************************************

			float3 m_param = m_ptr[ind_clamped];
			float2 s_param = s_ptr[ind_clamped];
			float4 q_param = q_ptr[ind_clamped];

			// *************************************************************************************

			s_param = make_float2(__expf(-s_param.x), __expf(-s_param.y));

			// *************************************************************************************

			float aa = q_param.x * q_param.x;
			float bb = q_param.y * q_param.y;
			float cc = q_param.z * q_param.z;
			float dd = q_param.w * q_param.w;
			float s = __fdividef(2.0f, aa + bb + cc + dd);

			float bs = q_param.y * s;  float cs = q_param.z * s;  float ds = q_param.w * s;
			float ab = q_param.x * bs; float ac = q_param.x * cs; float ad = q_param.x * ds;
			bb = bb * s;			   float bc = q_param.y * cs; float bd = q_param.y * ds;
			cc = cc * s;			   float cd = q_param.z * ds;       dd = dd * s;

			float Q11 = s_param.x * (1.0f - cc - dd);
			float Q12 = s_param.x * (bc + ad);
			float Q13 = s_param.x * (bd - ac);

			float Q21 = s_param.y * (bc - ad);
			float Q22 = s_param.y * (1.0f - bb - dd);
			float Q23 = s_param.y * (cd + ab);

			float Q31 = bd + ac;
			float Q32 = cd - ab;
			float Q33 = 1.0f - bb - cc;

			// *************************************************************************************

			float kappa_raw = __ldg(kappa_ptr + ind_clamped);
			float kappa = 1.0f + __logf(1.0f + __expf(kappa_raw));

			float kappa_inv;
			asm volatile ("rcp.approx.ftz.f32 %0, %1;" : "=f"(kappa_inv) : "f"(kappa));

			// *************************************************************************************

			float3 P_hit = make_float3(
				__fmaf_rn(v.x, t_hit, O.x),
				__fmaf_rn(v.y, t_hit, O.y),
				__fmaf_rn(v.z, t_hit, O.z)
			);

			float3 P_hit_prim = make_float3(
				P_hit.x - m_param.x,
				P_hit.y - m_param.y,
				P_hit.z - m_param.z
			);

			float2 uv = make_float2(
				__fmaf_rn(Q11, P_hit_prim.x, __fmaf_rn(Q12, P_hit_prim.y, Q13 * P_hit_prim.z)),
				__fmaf_rn(Q21, P_hit_prim.x, __fmaf_rn(Q22, P_hit_prim.y, Q23 * P_hit_prim.z))
			);

			// Paper (mesh modification): after an edit, A maps the coordinates of the
			// refitted orthogonal frame back to the original texture coordinates and
			// R restores the view direction of the primitive's original frame. Both
			// act on the appearance inputs only; the footprint (r_squared below) keeps
			// the refitted frame. appearance_ptr == nullptr (no edit): identity.
			float2 uv_texture = uv;
			float3 v_appearance = v;
			if (appearance_ptr != nullptr) {
				const float4 *frame = appearance_ptr + (ind_clamped << 2);
				float4 A_tex = __ldg(frame);
				float4 R_0 = __ldg(frame + 1);
				float4 R_1 = __ldg(frame + 2);
				float4 R_2 = __ldg(frame + 3);
				uv_texture = make_float2(
					__fmaf_rn(A_tex.x, uv.x, A_tex.y * uv.y),
					__fmaf_rn(A_tex.z, uv.x, A_tex.w * uv.y)
				);
				v_appearance = make_float3(
					__fmaf_rn(R_0.x, v.x, __fmaf_rn(R_0.y, v.y, R_0.z * v.z)),
					__fmaf_rn(R_1.x, v.x, __fmaf_rn(R_1.y, v.y, R_1.z * v.z)),
					__fmaf_rn(R_2.x, v.x, __fmaf_rn(R_2.y, v.y, R_2.z * v.z))
				);
			}

			// Piecewise-affine edit map (non-affine deformations inside one primitive):
			// the deformed polygon is split into 8 wedges around its centroid; wedge j
			// spans the deformed corners j, j + 1 and stores the inverse of [p_j p_{j+1}].
			// (alpha, beta) are the wedge coordinates of the hit; the wedge containing the
			// hit has both >= 0, so the one with the largest min(alpha, beta) is taken and
			// the hit is mapped to alpha c_j + beta c_{j+1}, c_j = the original corners.
			// The mapped point replaces uv for the texture AND for the footprint
			// (r_squared below), so the primitive follows its deformed corners exactly.
			if (piecewise_ptr != nullptr) {
				const float4 *wedges = piecewise_ptr + (ind_clamped << 3);
				const float c8 = 0.70710678118654752f;
				const float corner_x[9] = {1.0f, c8, 0.0f, -c8, -1.0f, -c8, 0.0f, c8, 1.0f};
				const float corner_y[9] = {0.0f, c8, 1.0f, c8, 0.0f, -c8, -1.0f, -c8, 0.0f};
				float best = -3.0e38f;
				float2 mapped = uv;
				#pragma unroll
				for (int j = 0; j < 8; ++j) {
					float4 P_inv = __ldg(wedges + j);
					float alpha = __fmaf_rn(P_inv.x, uv.x, P_inv.y * uv.y);
					float beta = __fmaf_rn(P_inv.z, uv.x, P_inv.w * uv.y);
					float score = fminf(alpha, beta);
					if (score > best) {
						best = score;
						mapped = make_float2(
							__fmaf_rn(alpha, corner_x[j], beta * corner_x[j + 1]),
							__fmaf_rn(alpha, corner_y[j], beta * corner_y[j + 1])
						);
					}
				}
				uv = mapped;
				uv_texture = mapped;
			}

			// LUT ENCODING
			float2 uv_normalized = make_float2(
				uv_texture.x * 0.29689279887990428378374198030042f,
				uv_texture.y * 0.29689279887990428378374198030042f
			);

			// *************************************************************************************

			float4 RGBA;

			int lane_id = threadIdx.x & 31;

			// No buffering
			#pragma unroll
			for (int k = 0; k < 4; ++k) {
				half2 B[max_input_size / 8];

				GenerateInputTensor(
					//uv, // LUT ENCODING
					uv_normalized, // LUT ENCODING

					v_appearance,

					conditioning_variable_ptr,
					ind_clamped,

					//features_P_hit_object_ptr, // LUT ENCODING
					features_shared, // LUT ENCODING
					conditioning_variable_size,

					k,
					B
				);

				float2 C[8] = {};

				Forward(
					A1_shared_int,
					b1_shared,
					A2_shared_int,
					b2_shared,
					A3_shared_int,
					b3_shared,

					k,
					input_size,
					input_stride,
					B,
					C
				);

				float x, y;
				float coord;

				x = __shfl_sync(-1, C[0].x, lane_id >> 1);
				y = __shfl_sync(-1, C[0].y, lane_id >> 1);
				x = (lane_id & 1) ? y : x;
				x = __shfl_sync(-1, x, ((lane_id & 3) << 3) + (lane_id >> 2));
				coord = __shfl_sync(-1, x, ((lane_id & 7) << 2));
				if ((lane_id & 24) == (k << 3)) RGBA.x = coord;
				coord = __shfl_sync(-1, x, ((lane_id & 7) << 2) + 1);
				if ((lane_id & 24) == (k << 3)) RGBA.y = coord;
				coord = __shfl_sync(-1, x, ((lane_id & 7) << 2) + 2);
				if ((lane_id & 24) == (k << 3)) RGBA.z = coord;
				coord = __shfl_sync(-1, x, ((lane_id & 7) << 2) + 3);
				if ((lane_id & 24) == (k << 3)) RGBA.w = coord;
			}

			// RGB modulation: 2^tanh(x) in (0.5, 2) by default (bounded residual), ReLU otherwise.
			// The fourth output is the optional learned opacity (sigmoid, disabled by default).
			if (bounded_residual_color_enabled) {
				constexpr float log_two = 0.6931471805599453f;
				RGBA.x = __expf(log_two * tanhf(RGBA.x));
				RGBA.y = __expf(log_two * tanhf(RGBA.y));
				RGBA.z = __expf(log_two * tanhf(RGBA.z));
			} else {
				RGBA.x = fmaxf(RGBA.x, 0.0f);
				RGBA.y = fmaxf(RGBA.y, 0.0f);
				RGBA.z = fmaxf(RGBA.z, 0.0f);
			}
			RGBA.x = __fmaf_rn(learned_color_weight, RGBA.x - 1.0f, 1.0f);
			RGBA.y = __fmaf_rn(learned_color_weight, RGBA.y - 1.0f, 1.0f);
			RGBA.z = __fmaf_rn(learned_color_weight, RGBA.z - 1.0f, 1.0f);
			asm volatile ("rcp.approx.ftz.f32 %0, %1;" : "=f"(RGBA.w) : "f"(1.0f + __expf(-RGBA.w)));
			RGBA.w = __fmaf_rn(learned_opacity_weight, RGBA.w - 1.0f, 1.0f);
			if (!learned_opacity_enabled) RGBA.w = 1.0f;

			// *************************************************************************************

			float4 RGBA_param = __ldg(RGBA_ptr + ind_clamped);
			float opacity1;
			asm volatile ("rcp.approx.ftz.f32 %0, %1;" : "=f"(opacity1) : "f"(1.0f + __expf(-RGBA_param.w)));

			float r_squared = __fmaf_rn(uv.x, uv.x, uv.y * uv.y);

			// to maintain consistency of T computation between Forward and Backward method
			float r_squared_pow_kappa_minus_one = __powf(r_squared, kappa - 1.0f);
			if (isnan(r_squared_pow_kappa_minus_one))
				r_squared_pow_kappa_minus_one = 0.0f;

			float r_squared_pow_kappa = r_squared * r_squared_pow_kappa_minus_one;

			// alpha_i = alpha_const * N(u, v; kappa) (times the learned opacity when enabled),
			// multiplied by current transmittance T for front-to-back compositing.
			float opacity = T * (opacity1 * __expf(-0.5f * kappa_inv * r_squared_pow_kappa) * RGBA.w);

			if ((ind != -1) && (T >= T_threshold)) {
				// Feature visualization replaces only the final per-primitive RGB.
				// Opacity and compositing remain identical to standard FlaRe inference.
				float3 hit_RGB;
				if (override_colors != nullptr) {
					hit_RGB = override_colors[ind_clamped];
				} else {
					hit_RGB = make_float3(
						RGBA_param.x * RGBA.x,
						RGBA_param.y * RGBA.y,
						RGBA_param.z * RGBA.z
					);
				}
				// Paper: standard FlaRe compositing accumulates c_const * c_MLP.
				// Feature visualization may override that final per-primitive color.
				RGB_aggregated.x = __fmaf_rn(hit_RGB.x, opacity, RGB_aggregated.x);
				RGB_aggregated.y = __fmaf_rn(hit_RGB.y, opacity, RGB_aggregated.y);
				RGB_aggregated.z = __fmaf_rn(hit_RGB.z, opacity, RGB_aggregated.z);

				// Match the 2DGS renderer: orient the surfel normal toward the
				// camera, then composite it with the exact same alpha weight as RGB.
				float normal_sign = (__fmaf_rn(Q31, v.x, __fmaf_rn(Q32, v.y, Q33 * v.z)) > 0.0f) ? -1.0f : 1.0f;
				normal_aggregated.x = __fmaf_rn(normal_sign * Q31, opacity, normal_aggregated.x);
				normal_aggregated.y = __fmaf_rn(normal_sign * Q32, opacity, normal_aggregated.y);
				normal_aggregated.z = __fmaf_rn(normal_sign * Q33, opacity, normal_aggregated.z);
				expected_depth_numerator = __fmaf_rn(t_hit, opacity, expected_depth_numerator);

				T = T - opacity;
			}
		}

		// *****************************************************************************************

		if (tid < number_of_rays) {
			bool is_active = ((ind != -1) && (T >= T_threshold));

			// background color
			if (!is_active) {
				RGB_aggregated.x = __fmaf_rn(bg_color.x, T, RGB_aggregated.x);
				RGB_aggregated.y = __fmaf_rn(bg_color.y, T, RGB_aggregated.y);
				RGB_aggregated.z = __fmaf_rn(bg_color.z, T, RGB_aggregated.z);
			}

			bitmap_ptr[pixel_ind] = make_float3(
				RGB_aggregated.x,
				RGB_aggregated.y,
				RGB_aggregated.z
			);
			if (normal_ptr) normal_ptr[pixel_ind] = normal_aggregated;
			if (alpha_ptr) alpha_ptr[pixel_ind] = 1.0f - T;
			if (expected_depth_numerator_ptr) expected_depth_numerator_ptr[pixel_ind] = expected_depth_numerator;
			t_min_ptr[pixel_ind] = (ind != -1) ? nextafter(t_hit, INFINITY) : INFINITY;
			T_ptr[pixel_ind] = T;

			is_active_ptr[tid] = is_active;
		}

		// *****************************************************************************************
	}
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer_CUDA::Forward_inference(
	half2 *conditioning_variable,
	float *features_P_hit_object,
	int conditioning_variable_size,

	half *A1,
	float *b1,
	half *A2,
	float *b2,
	half *A3,
	float *b3,

	float3 *O,
	float3 *v,
	float3 *bitmap,
	float3 *normal,
	float *alpha,
	float *expected_depth_numerator,

	int number_of_rays,

	float3 bg_color,

	float3 *m,
	float2 *s,
	float4 *q,
	float4 *RGBA,
	float *kappa,

	float T_threshold,
	float3 *override_colors
) {
	cudaError_t error_CUDA;
	CUresult error_CUDA_Driver_API;
	OptixResult error_OptiX;
	cudaEvent_t profile_events[7] = {};
	if (profiling_enabled) {
		forward_profile.Reset();
		forward_profile.active_rays.push_back(number_of_rays);
		CreateProfileEvents(profile_events);
		RecordProfileEvent(profile_events[0], stream);
	}

	// *********************************************************************************************

	const int input_size = fixed_encoding_size + conditioning_variable_size;
	const int input_stride = ((input_size + 63) / 64) * 64;
	const int size =
		(sizeof(half) * 64 * input_stride) +
		(sizeof(float) * 64) +
		(sizeof(half) * 64 * 64) +
		(sizeof(float) * 64) + 
		(sizeof(half) * 16 * 64) +
		(sizeof(float) * 16) +
		(sizeof(float) * (((16 * 16) + (25 * 25) + (40 * 40) + (64 * 64)) * 2));

	error_CUDA = cudaFuncSetAttribute(Forward_inference_CUDA_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, size);
	if (error_CUDA != CUDA_SUCCESS) throw 0;

	// *********************************************************************************************

	error_CUDA_Driver_API = cuMemsetD32Async((CUdeviceptr)t_min, 0, number_of_rays, stream);
	if (error_CUDA_Driver_API != CUDA_SUCCESS) throw 0;

	float value = 1.0f;
	error_CUDA_Driver_API = cuMemsetD32Async((CUdeviceptr)T, (unsigned &)value, number_of_rays, stream);
	if (error_CUDA_Driver_API != CUDA_SUCCESS) throw 0;

	try {
		thrust::sequence(
			thrust::cuda::par.on(stream),
			thrust::device_pointer_cast(ray_indices[0]),
			thrust::device_pointer_cast(ray_indices[0]) + number_of_rays
		);
	} catch (...) {
		throw 0;
	}
	if (profiling_enabled) {
		RecordProfileEvent(profile_events[1], stream);
		if (cudaEventSynchronize(profile_events[1]) != cudaSuccess) throw 0;
		forward_profile.setup_ms += ElapsedProfileMs(profile_events[0], profile_events[1]);
	}

	// *********************************************************************************************

	SLaunchParams launchParams;

	launchParams.O = (float3 *)O;
	launchParams.v = (float3 *)v;
	launchParams.t_min = t_min;
	launchParams.AS = IAS;
	launchParams.t = t_hit;
	launchParams.indices = indices_hit;

	// *********************************************************************************************

	int pass_num = 0;

	while (number_of_rays > 0) {
		if (profiling_enabled) RecordProfileEvent(profile_events[0], stream);
		launchParams.ray_indices = ray_indices[pass_num & 1];

		error_CUDA = cudaMemcpyAsync(launchParamsBuffer, &launchParams, sizeof(SLaunchParams) * 1, cudaMemcpyHostToDevice, stream);
		if (error_CUDA != cudaSuccess) throw 0;

		int counter_host = 0;
		error_CUDA = cudaMemcpyToSymbolAsync(counter, &counter_host, sizeof(int) * 1, 0, cudaMemcpyHostToDevice, stream);
		if (error_CUDA != cudaSuccess) throw 0;
		if (profiling_enabled) RecordProfileEvent(profile_events[1], stream);

		// *****************************************************************************************

		error_OptiX = optixLaunch(
			pipeline,
			stream,
			(CUdeviceptr)launchParamsBuffer,
			sizeof(SLaunchParams) * 1,
			sbt,
			number_of_rays,
			1,
			1
		);
		if (error_OptiX != OPTIX_SUCCESS) throw 0;
		if (profiling_enabled) RecordProfileEvent(profile_events[2], stream);

		// *****************************************************************************************

		Forward_inference_CUDA_kernel<<<min((number_of_rays + (threads_per_block - 1)) / threads_per_block, SM_count), threads_per_block, size, stream>>>(
			conditioning_variable,
			features_P_hit_object,
			conditioning_variable_size,

			A1,
			b1,
			A2,
			b2,
			A3,
			b3,

			O, v,
			ray_indices[pass_num & 1],
			t_hit, indices_hit, t_min, T, is_active, bitmap, normal, alpha, expected_depth_numerator,

			number_of_rays,

			bg_color,

			m, s, q, RGBA, kappa,

			T_threshold,
			learned_opacity_enabled,
			learned_opacity_weight,
			learned_color_weight,
			bounded_residual_color_enabled,
			override_colors,
			appearance_correction,
			piecewise_correction
		);
		error_CUDA = cudaGetLastError();
		if (error_CUDA != cudaSuccess) throw 0;
		if (profiling_enabled) RecordProfileEvent(profile_events[3], stream);

		// *****************************************************************************************

		try {
			thrust::exclusive_scan(
				thrust::cuda::par.on(stream),
				thrust::device_pointer_cast(is_active),
				thrust::device_pointer_cast(is_active) + number_of_rays,
				thrust::device_pointer_cast(indices_hit)
			);
			if (profiling_enabled) RecordProfileEvent(profile_events[4], stream);

			thrust::scatter_if(
				thrust::cuda::par.on(stream),
				thrust::device_pointer_cast(ray_indices[pass_num & 1]),
				thrust::device_pointer_cast(ray_indices[pass_num & 1]) + number_of_rays,
				thrust::device_pointer_cast(indices_hit),
				thrust::device_pointer_cast(is_active),
				thrust::device_pointer_cast(ray_indices[(pass_num + 1) & 1])
			);
			if (profiling_enabled) RecordProfileEvent(profile_events[5], stream);

			number_of_rays = thrust::reduce(
				thrust::cuda::par.on(stream),
				thrust::device_pointer_cast(is_active),
				thrust::device_pointer_cast(is_active) + number_of_rays
			);
			if (profiling_enabled) {
				RecordProfileEvent(profile_events[6], stream);
				if (cudaEventSynchronize(profile_events[6]) != cudaSuccess) throw 0;
				forward_profile.pass_setup_ms += ElapsedProfileMs(profile_events[0], profile_events[1]);
				forward_profile.optix_ms += ElapsedProfileMs(profile_events[1], profile_events[2]);
				forward_profile.kernel_ms += ElapsedProfileMs(profile_events[2], profile_events[3]);
				forward_profile.scan_ms += ElapsedProfileMs(profile_events[3], profile_events[4]);
				forward_profile.scatter_ms += ElapsedProfileMs(profile_events[4], profile_events[5]);
				forward_profile.reduce_ms += ElapsedProfileMs(profile_events[5], profile_events[6]);
				forward_profile.active_rays.push_back(number_of_rays);
			}
		} catch (...) {
			throw 0;
		}

		// *****************************************************************************************

		++pass_num;
	}
	if (profiling_enabled) DestroyProfileEvents(profile_events);
}
