#include "Header.cuh"
#include "optix_device.h"

// *** *** *** *** ***

extern "C" __constant__ SLaunchParams optixLaunchParams;

// *** *** *** *** ***

// Paper: G(r) is the bounded, ordered set of ray-proxy intersections used
// by the neural renderer for front-to-back compositing.
//
// The set lives in the 32 payload registers: slot i holds t in payload 2i and
// the Gaussian index in payload 2i + 1, sorted by t. Empty slots hold
// t = INFINITY and index -1, so no hit counter is needed.
static_assert(HIT_BUFFER_SIZE * 2 == 32, "the hit buffer must fill the 32 payload registers");

template <int i> static __forceinline__ __device__ unsigned GetPayload();
template <int i> static __forceinline__ __device__ void SetPayload(unsigned value);

#define FLARE_PAYLOAD_ACCESSORS(i) \
	template <> __forceinline__ __device__ unsigned GetPayload<i>() { return optixGetPayload_##i(); } \
	template <> __forceinline__ __device__ void SetPayload<i>(unsigned value) { optixSetPayload_##i(value); }

FLARE_PAYLOAD_ACCESSORS(0)  FLARE_PAYLOAD_ACCESSORS(1)  FLARE_PAYLOAD_ACCESSORS(2)  FLARE_PAYLOAD_ACCESSORS(3)
FLARE_PAYLOAD_ACCESSORS(4)  FLARE_PAYLOAD_ACCESSORS(5)  FLARE_PAYLOAD_ACCESSORS(6)  FLARE_PAYLOAD_ACCESSORS(7)
FLARE_PAYLOAD_ACCESSORS(8)  FLARE_PAYLOAD_ACCESSORS(9)  FLARE_PAYLOAD_ACCESSORS(10) FLARE_PAYLOAD_ACCESSORS(11)
FLARE_PAYLOAD_ACCESSORS(12) FLARE_PAYLOAD_ACCESSORS(13) FLARE_PAYLOAD_ACCESSORS(14) FLARE_PAYLOAD_ACCESSORS(15)
FLARE_PAYLOAD_ACCESSORS(16) FLARE_PAYLOAD_ACCESSORS(17) FLARE_PAYLOAD_ACCESSORS(18) FLARE_PAYLOAD_ACCESSORS(19)
FLARE_PAYLOAD_ACCESSORS(20) FLARE_PAYLOAD_ACCESSORS(21) FLARE_PAYLOAD_ACCESSORS(22) FLARE_PAYLOAD_ACCESSORS(23)
FLARE_PAYLOAD_ACCESSORS(24) FLARE_PAYLOAD_ACCESSORS(25) FLARE_PAYLOAD_ACCESSORS(26) FLARE_PAYLOAD_ACCESSORS(27)
FLARE_PAYLOAD_ACCESSORS(28) FLARE_PAYLOAD_ACCESSORS(29) FLARE_PAYLOAD_ACCESSORS(30) FLARE_PAYLOAD_ACCESSORS(31)

#undef FLARE_PAYLOAD_ACCESSORS

// Inserts (t, index) into slots i..15, shifting larger entries one slot back.
template <int i> static __forceinline__ __device__ void InsertHit(float t, unsigned index) {
	if constexpr (i < HIT_BUFFER_SIZE) {
		const float t_slot = __uint_as_float(GetPayload<2 * i>());
		if (t < t_slot) {
			const unsigned index_slot = GetPayload<(2 * i) + 1>();
			SetPayload<2 * i>(__float_as_uint(t));
			SetPayload<(2 * i) + 1>(index);
			t = t_slot;
			index = index_slot;
		}
		InsertHit<i + 1>(t, index);
	}
}

// *** *** *** *** ***

static __forceinline__ __device__ void TraceHits(float3 O, float3 v, float t_min, int output_ind, int number_of_rays) {
	unsigned p[32];

	#pragma unroll
	for (int i = 0; i < HIT_BUFFER_SIZE; ++i) {
		p[2 * i] = __float_as_uint(INFINITY);
		p[(2 * i) + 1] = 0xffffffffu;
	}

	optixTrace(
		optixLaunchParams.AS,
		O,
		v,
		t_min,
		INFINITY,
		0.0f,
		OptixVisibilityMask(255),
		OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
		0,
		1,
		0,

		p[0],  p[1],  p[2],  p[3],  p[4],  p[5],  p[6],  p[7],
		p[8],  p[9],  p[10], p[11], p[12], p[13], p[14], p[15],
		p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23],
		p[24], p[25], p[26], p[27], p[28], p[29], p[30], p[31]
	);

	// *********************************************************************************************

	float *t = optixLaunchParams.t;
	int *indices = optixLaunchParams.indices;

	#pragma unroll
	for (int i = 0; i < HIT_BUFFER_SIZE; ++i) {
		int element_index = (i * number_of_rays) + output_ind;

		t[element_index] = __uint_as_float(p[2 * i]);
		indices[element_index] = (int)p[(2 * i) + 1];
	}
}

// *** *** *** *** ***

extern "C" __global__ void __raygen__test() {
	uint3 launch_index = optixGetLaunchIndex();
	uint3 launch_dimensions = optixGetLaunchDimensions();

	int pixel_ind = launch_index.x;
	int number_of_rays = launch_dimensions.x;

	TraceHits(
		optixLaunchParams.O[pixel_ind],
		optixLaunchParams.v[pixel_ind],
		optixLaunchParams.t_min[pixel_ind],
		pixel_ind,
		number_of_rays
	);
}

// *** *** *** *** ***

extern "C" __global__ void __raygen__() {
	uint3 launch_index = optixGetLaunchIndex();
	uint3 launch_dimensions = optixGetLaunchDimensions();

	int pixel_ind = launch_index.x;
	int ray_ind = optixLaunchParams.ray_indices[pixel_ind];
	int number_of_rays = launch_dimensions.x;

	TraceHits(
		optixLaunchParams.O[ray_ind],
		optixLaunchParams.v[ray_ind],
		optixLaunchParams.t_min[ray_ind],
		pixel_ind,
		number_of_rays
	);
}

// *** *** *** *** ***

// Paper: collect every relevant primitive hit and keep the payload sorted by t.
extern "C" __global__ void __anyhit__() {
	const float t_hit = optixGetRayTmax();

	// Slot 15 is empty (INFINITY) until the buffer is full. A hit behind the
	// 16th one is accepted, which shrinks the ray's t_max and culls everything
	// farther; a hit at exactly the 16th distance is dropped.
	const float t_last = __uint_as_float(GetPayload<(2 * HIT_BUFFER_SIZE) - 2>());
	if (t_hit > t_last) return;
	if (t_hit < t_last) InsertHit<0>(t_hit, optixGetInstanceIndex());

	optixIgnoreIntersection();
}
