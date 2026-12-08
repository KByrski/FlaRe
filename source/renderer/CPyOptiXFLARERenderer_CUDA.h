#pragma once

// *** *** *** *** ***

#include "Header.cuh"

#include <vector>

// *** *** *** *** ***

struct RendererLoopProfile {
	double setup_ms = 0.0;
	double pass_setup_ms = 0.0;
	double optix_ms = 0.0;
	double kernel_ms = 0.0;
	double scan_ms = 0.0;
	double scatter_ms = 0.0;
	double reduce_ms = 0.0;
	std::vector<int> active_rays;

	void Reset() {
		setup_ms = pass_setup_ms = optix_ms = kernel_ms = 0.0;
		scan_ms = scatter_ms = reduce_ms = 0.0;
		active_rays.clear();
	}
};

// 0 makes Backward trace the BVH again instead of replaying the stored
// Forward_training hits (for A/B tests).
#ifndef FLARE_REUSE_FORWARD_HITS_DEFAULT
#define FLARE_REUSE_FORWARD_HITS_DEFAULT 1
#endif

class CPyOptiXFLARERenderer_CUDA {
	public:
		CPyOptiXFLARERenderer_CUDA(
			int number_of_sides, float chi_square_squared_radius, int max_batch_size
		);

		void SetProfilingEnabled(bool enabled) { profiling_enabled = enabled; }
		void SetLearnedOpacityEnabled(bool enabled) { learned_opacity_enabled = enabled; }
		void SetLearnedOpacityParameters(float weight, float identity_weight) {
			learned_opacity_weight = weight;
			learned_opacity_identity_weight = identity_weight;
		}
		void SetLearnedColorWeight(float weight) { learned_color_weight = weight; }
		void SetBoundedResidualColorEnabled(bool enabled) { bounded_residual_color_enabled = enabled; }
		void SetUVGeometryGradientsEnabled(bool enabled) { uv_geometry_gradients_enabled = enabled; }
		void SetReuseForwardHits(bool enabled) {
			reuse_forward_hits = enabled;
			stored_passes.clear();
		}
		// false (frozen decoder): Backward skips the gradients of the decoder weights and LUT features.
		void SetDecoderGradientsEnabled(bool enabled) { decoder_gradients_enabled = enabled; }
		// Editing (paper, mesh modification): per primitive 16 floats = a 2x2
		// texture-coordinate matrix A (row-major) and a 3x3 view-direction rotation
		// (row-major, rows padded to four floats), applied by Forward_inference to
		// the decoder inputs only. nullptr = identity.
		void SetAppearanceCorrection(const float4 *frames) { appearance_correction = frames; }
		// Editing, non-affine deformations: per primitive 8 x float4 = the inverses of
		// [p_j p_{j+1}] of the 8 wedges of the deformed polygon (refitted frame, units of
		// the refitted footprint). Forward_inference maps the hit piecewise-affinely to the
		// original coordinates for the texture and the footprint. nullptr = off.
		void SetPiecewiseCorrection(const float4 *wedges) { piecewise_correction = wedges; }
		const RendererLoopProfile &GetForwardProfile() const { return forward_profile; }
		const RendererLoopProfile &GetBackwardProfile() const { return backward_profile; }

		void SetGeometry(
			float *m, float *s, float *q, float *opacity, float *kappa,
			int number_of_Gaussians
		);

		void Render(
			float *O, float *v, float *t_min,
			int size,
			float *t, int *indices
		);

		void GetMedianDepth_base(
			float3 *O,
			float3 *v,

			int number_of_rays,

			float3 *m,
			float2 *s,
			float4 *q,
			float4 *RGBA,
			float *kappa,

			float T_threshold,

			float2 *depth_and_index
		);

		void Forward_training_base(
			float3 *O,
			float3 *v,
			float3 *bitmap,

			int number_of_rays,

			float3 bg_color,

			float3 *m,
			float2 *s,
			float4 *q,
			float4 *RGBA,
			float *kappa,

			float T_threshold,

			float4 *depth_reg_accums,
			float reg_a,
			float reg_b,

			float2 *depth_and_index,
			float3 *surface_normal,
			float4 *normal_reg_accums
		);

		void Forward_inference_base(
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

			float T_threshold
		);

		void Backward_base(
			float3 *O,
			float3 *v,

			int number_of_rays,

			float3 bg_color,

			float3 *m,
			float2 *s,
			float4 *q,
			float4 *RGBA,
			float *kappa,

			float3 *I,
			float3 *dL_dI,
			float *dL_dRGB,
			float *dL_dA,
			float *dL_d_kappa,
			float *dL_dm,
			float *dL_ds,
			float *dL_dq,

			float T_threshold,

			float4 *depth_reg_accums,
			float4 *depth_normal_reg_prefix_sums,
			float lambda_depth,
			float reg_a,
			float reg_b,

			float2 *depth_and_index,
			float3 *surface_normal,
			float4 *normal_reg_accums,
			float lambda_normal,

			float *pixel_error,
			float *error_score,
			float *visibility_score,
			float error_path_weight,

			float3 *screen_R,
			float3 *screen_D,
			float3 *camera_F,
			int *camera_indices,
			float *projected_gradient,
			int number_of_Gaussians,
			float projected_gradient_path_weight
		);

		void GetMedianDepth(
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

			int number_of_rays,

			float3 *m,
			float2 *s,
			float4 *q,
			float4 *RGBA,
			float *kappa,

			float T_threshold,

			float2 *depth_and_index
		);

		void Forward_training(
			float *conditioning_projection,
			float *features_P_hit_object,

			half *A1,
			float *b1,
			half *A2,
			float *b2,
			half *A3,
			float *b3,

			float3 *O,
			float3 *v,
			float3 *bitmap,

			int number_of_rays,

			float3 bg_color,

			float3 *m,
			float2 *s,
			float4 *q,
			float4 *RGBA,
			float *kappa,

			float T_threshold,

			float4 *depth_reg_accums,
			float reg_a,
			float reg_b,

			float2 *depth_and_index,
			float3 *surface_normal,
			float4 *normal_reg_accums
		);

		void Forward_inference(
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
		);

		void Backward(
			float *conditioning_projection,
			float *features_P_hit_object,

			half *A1,
			float *b1,
			half *A2,
			float *b2,
			half *A3,
			float *b3,

			float3 *O,
			float3 *v,

			int number_of_rays,

			float3 bg_color,

			float3 *m,
			float2 *s,
			float4 *q,
			float4 *RGBA,
			float *kappa,

			float3 *I,
			float3 *dL_dI,
			float *dL_dRGB,
			float *dL_dA,
			float *dL_d_kappa,
			float *dL_dw3,
			float *dL_db3,
			float *dL_dw2,
			float *dL_db2,
			float *dL_dw1,
			float *dL_db1,
			float *dL_d_conditioning_projection,
			float *dL_d_deatures,
			float *dL_dm,
			float *dL_ds,
			float *dL_dq,

			float T_threshold,

			float4 *depth_reg_accums,
			float4 *depth_normal_reg_prefix_sums,
			float lambda_depth,
			float reg_a,
			float reg_b,

			float2 *depth_and_index,
			float3 *surface_normal,
			float4 *normal_reg_accums,
			float lambda_normal,

			float *pixel_error,
			float *error_score,
			float *visibility_score,
			float error_path_weight,

			float3 *screen_R,
			float3 *screen_D,
			float3 *camera_F,
			int *camera_indices,
			float *projected_gradient,
			int number_of_Gaussians,
			float projected_gradient_path_weight
		);

	private:
		bool profiling_enabled = false;
		bool learned_opacity_enabled = true;
		float learned_opacity_weight = 1.0f;
		float learned_opacity_identity_weight = 0.0f;
		float learned_color_weight = 1.0f;
		bool bounded_residual_color_enabled = false;
		// False keeps the LUT gradient with respect to (u, v) out of dL/dm, dL/ds and dL/dq.
		bool uv_geometry_gradients_enabled = true;
		const float4 *appearance_correction = nullptr;
		const float4 *piecewise_correction = nullptr;
		RendererLoopProfile forward_profile;
		RendererLoopProfile backward_profile;

		float chi_square_squared_radius;

		OptixDeviceContext optixContext;
		OptixModule module;
		OptixProgramGroup raygenPG_test;
		OptixProgramGroup raygenPG;
		OptixProgramGroup missPG;
		OptixProgramGroup hitgroupPG;
		OptixPipeline pipeline;
		OptixShaderBindingTable *sbt_test;
		OptixShaderBindingTable *sbt;

		void *raygenRecordsBuffer_test;
		void *raygenRecordsBuffer;
		void *missRecordsBuffer;
		void *hitgroupRecordsBuffer;

		float3 *Gaussian_as_polygon_vertices;
		int3 *Gaussian_as_polygon_indices;
		OptixTraversableHandle GAS;

		unsigned long long *compactedSizeBuffer;
		unsigned long long tempBufferSize;
		void *tempBuffer;
		unsigned outputBufferSize;
		void *outputBuffer;
		void *GASBuffer;
		unsigned long long instancesBufferSize;
		void *instancesBuffer;

		OptixTraversableHandle IAS;

		unsigned long long IASBufferSize;
		void *IASBuffer;
		size_t instances_capacity = 0;
		size_t IAS_capacity = 0;
		void *IAS_temp_buffer = NULL;
		size_t IAS_temp_capacity = 0;
		void *IAS_build_buffer = NULL;
		size_t IAS_build_capacity = 0;
		unsigned long long *IAS_compacted_size = NULL;
		void *launchParamsBuffer;

		// *** *** *** *** ***

		int SM_count;

		// *** *** *** *** ***

		cudaStream_t stream;

		float *t_min;
		float *T;
		int *ray_indices[2];
		float *t_hit;
		int *indices_hit;
		int *is_active;
		int *scan_output;

		// *** *** *** *** ***

		// Forward_training keeps the ray list and the hit buffer of every pass so
		// that the following Backward replays the same passes without tracing the
		// BVH again. The store is used once and only for the same rays, geometry
		// and termination threshold.
		struct StoredPass {
			int number_of_rays;
			int *ray_indices;
			float *t_hit;
			int *indices_hit;
		};
		StoredPass AllocateStoredPass(int number_of_rays);

		bool reuse_forward_hits = FLARE_REUSE_FORWARD_HITS_DEFAULT;
		bool decoder_gradients_enabled = true;
		std::vector<StoredPass> stored_passes;
		std::vector<std::pair<char *, size_t>> hit_store_chunks; // grow-only
		size_t hit_store_chunk = 0;
		size_t hit_store_offset = 0;
		const float3 *stored_O = nullptr;
		const float3 *stored_v = nullptr;
		int stored_number_of_rays = 0;
		float stored_T_threshold = 0.0f;
		unsigned long long geometry_version = 0;
		unsigned long long stored_geometry_version = 0;
};
