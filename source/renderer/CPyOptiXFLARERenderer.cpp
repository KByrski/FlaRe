#ifdef _WIN32
	#define NOMINMAX
#endif

#include "constants.h"
#include "CPyOptiXFLARERenderer.h"

// *** *** *** *** ***

namespace {

int ValidateDescriptorLayout(torch::Tensor &conditioning_variable, torch::Tensor &A1) {
	TORCH_CHECK(conditioning_variable.is_cuda(), "conditioning_variable must be a CUDA tensor");
	TORCH_CHECK(conditioning_variable.is_contiguous(), "conditioning_variable must be contiguous");
	TORCH_CHECK(conditioning_variable.scalar_type() == torch::kFloat16,
		"conditioning_variable must use float16 in the renderer");
	TORCH_CHECK(conditioning_variable.dim() == 2,
		"conditioning_variable must have shape [N, descriptor_dim]");
	const int descriptor_dim = static_cast<int>(conditioning_variable.size(1));
	TORCH_CHECK(
		descriptor_dim == 16 || descriptor_dim == 32 || descriptor_dim == 48 ||
		descriptor_dim == 64 || descriptor_dim == 96,
		"descriptor_dim must be one of 16, 32, 48, 64, or 96; got ", descriptor_dim
	);
	TORCH_CHECK(A1.is_cuda() && A1.is_contiguous() && A1.scalar_type() == torch::kFloat16,
		"A1 must be a contiguous CUDA float16 tensor");
	TORCH_CHECK(A1.dim() == 2 && A1.size(0) == 64 && A1.size(1) == 32 + descriptor_dim,
		"A1 must have shape [64, ", 32 + descriptor_dim, "] for descriptor_dim=", descriptor_dim,
		"; got ", A1.sizes());
	return descriptor_dim;
}

void ValidateProjectedTrainingLayout(
	torch::Tensor &conditioning_projection, torch::Tensor &A1
) {
	TORCH_CHECK(
		conditioning_projection.is_cuda() && conditioning_projection.is_contiguous() &&
		conditioning_projection.scalar_type() == torch::kFloat32,
		"conditioning_projection must be a contiguous CUDA float32 tensor"
	);
	TORCH_CHECK(
		conditioning_projection.dim() == 2 && conditioning_projection.size(1) == 64,
		"conditioning_projection must have shape [N, 64]; got ",
		conditioning_projection.sizes()
	);
	TORCH_CHECK(
		A1.is_cuda() && A1.is_contiguous() && A1.scalar_type() == torch::kFloat16,
		"projected training A1 must be a contiguous CUDA float16 tensor"
	);
	TORCH_CHECK(
		A1.dim() == 2 && A1.size(0) == 64 && A1.size(1) == 32,
		"projected training A1 must have shape [64, 32]; got ", A1.sizes()
	);
}

} // namespace

// *** *** *** *** ***

CPyOptiXFLARERenderer::CPyOptiXFLARERenderer(
	int number_of_sides, float chi_square_squared_radius, int max_batch_size
) :
	renderer(number_of_sides, chi_square_squared_radius, max_batch_size)
{
}

void CPyOptiXFLARERenderer::SetProfilingEnabled(bool enabled) {
	renderer.SetProfilingEnabled(enabled);
}

void CPyOptiXFLARERenderer::SetLearnedOpacityEnabled(bool enabled) {
	renderer.SetLearnedOpacityEnabled(enabled);
}

void CPyOptiXFLARERenderer::SetLearnedOpacityParameters(
	float weight, float identity_weight
) {
	TORCH_CHECK(weight >= 0.0f && weight <= 1.0f,
		"Learned opacity weight must be in [0, 1], got ", weight);
	TORCH_CHECK(identity_weight >= 0.0f,
		"Learned opacity identity weight must be non-negative, got ",
		identity_weight);
	renderer.SetLearnedOpacityParameters(weight, identity_weight);
}

void CPyOptiXFLARERenderer::SetLearnedColorWeight(float weight) {
	TORCH_CHECK(weight >= 0.0f && weight <= 1.0f,
		"Learned color weight must be in [0, 1], got ", weight);
	renderer.SetLearnedColorWeight(weight);
}

void CPyOptiXFLARERenderer::SetBoundedResidualColorEnabled(bool enabled) {
	renderer.SetBoundedResidualColorEnabled(enabled);
}

void CPyOptiXFLARERenderer::SetUVGeometryGradientsEnabled(bool enabled) {
	renderer.SetUVGeometryGradientsEnabled(enabled);
}

void CPyOptiXFLARERenderer::SetReuseForwardHits(bool enabled) {
	renderer.SetReuseForwardHits(enabled);
}

void CPyOptiXFLARERenderer::SetDecoderGradientsEnabled(bool enabled) {
	renderer.SetDecoderGradientsEnabled(enabled);
}

void CPyOptiXFLARERenderer::SetAppearanceCorrection(torch::Tensor &frames) {
	TORCH_CHECK(frames.is_cuda(), "Appearance correction must be a CUDA tensor");
	TORCH_CHECK(frames.scalar_type() == torch::kFloat32, "Appearance correction must be float32");
	TORCH_CHECK(frames.dim() == 2 && frames.size(1) == 16,
		"Appearance correction must have shape [number_of_Gaussians, 16], got ", frames.sizes());
	TORCH_CHECK(frames.is_contiguous(), "Appearance correction must be contiguous");
	appearance_frames = frames;
	renderer.SetAppearanceCorrection((const float4 *)appearance_frames.data_ptr());
}

void CPyOptiXFLARERenderer::ClearAppearanceCorrection() {
	renderer.SetAppearanceCorrection(nullptr);
	appearance_frames = torch::Tensor();
}

void CPyOptiXFLARERenderer::SetPiecewiseCorrection(torch::Tensor &wedges) {
	TORCH_CHECK(wedges.is_cuda(), "Piecewise correction must be a CUDA tensor");
	TORCH_CHECK(wedges.scalar_type() == torch::kFloat32, "Piecewise correction must be float32");
	TORCH_CHECK(wedges.dim() == 2 && wedges.size(1) == 32,
		"Piecewise correction must have shape [number_of_Gaussians, 32], got ", wedges.sizes());
	TORCH_CHECK(wedges.is_contiguous(), "Piecewise correction must be contiguous");
	piecewise_wedges = wedges;
	renderer.SetPiecewiseCorrection((const float4 *)piecewise_wedges.data_ptr());
}

void CPyOptiXFLARERenderer::ClearPiecewiseCorrection() {
	renderer.SetPiecewiseCorrection(nullptr);
	piecewise_wedges = torch::Tensor();
}

void CPyOptiXFLARERenderer::SetErrorAccumulationBuffers(
	torch::Tensor &pixel_error,
	torch::Tensor &error_score,
	torch::Tensor &visibility_score,
	float path_weight
) {
	TORCH_CHECK(
		pixel_error.is_cuda() && pixel_error.is_contiguous() &&
		pixel_error.scalar_type() == torch::kFloat32,
		"pixel_error must be a contiguous CUDA float32 tensor"
	);
	TORCH_CHECK(
		error_score.is_cuda() && error_score.is_contiguous() &&
		error_score.scalar_type() == torch::kFloat32,
		"error_score must be a contiguous CUDA float32 tensor"
	);
	TORCH_CHECK(
		visibility_score.is_cuda() && visibility_score.is_contiguous() &&
		visibility_score.scalar_type() == torch::kFloat32,
		"visibility_score must be a contiguous CUDA float32 tensor"
	);
	TORCH_CHECK(pixel_error.dim() == 1, "pixel_error must have shape [number_of_rays]");
	TORCH_CHECK(
		error_score.dim() == 1,
		"error_score must have shape [number_of_Gaussians]"
	);
	TORCH_CHECK(
		visibility_score.dim() == 1,
		"visibility_score must have shape [number_of_Gaussians]"
	);
	TORCH_CHECK(path_weight >= 0.0f, "path_weight must be non-negative");
	error_pixel_buffer = pixel_error;
	error_score_buffer = error_score;
	visibility_score_buffer = visibility_score;
	error_path_weight = path_weight;
	error_accumulation_enabled = true;
}

void CPyOptiXFLARERenderer::SetProjectedGradientBuffers(
	torch::Tensor &screen_R,
	torch::Tensor &screen_D,
	torch::Tensor &camera_F,
	torch::Tensor &camera_indices,
	torch::Tensor &projected_gradient,
	float path_weight
) {
	auto validate_basis = [](torch::Tensor &tensor, const char *name) {
		TORCH_CHECK(
			tensor.is_cuda() && tensor.is_contiguous() &&
			tensor.scalar_type() == torch::kFloat32,
			name, " must be a contiguous CUDA float32 tensor"
		);
		TORCH_CHECK(
			tensor.dim() == 2 && tensor.size(1) == 3,
			name, " must have shape [number_of_rays, 3]"
		);
	};
	validate_basis(screen_R, "screen_R");
	validate_basis(screen_D, "screen_D");
	validate_basis(camera_F, "camera_F");
	TORCH_CHECK(
		screen_D.sizes() == screen_R.sizes() && camera_F.sizes() == screen_R.sizes(),
		"screen_R, screen_D, and camera_F must have identical shapes"
	);
	TORCH_CHECK(
		camera_indices.is_cuda() && camera_indices.is_contiguous() &&
		camera_indices.scalar_type() == torch::kInt32,
		"camera_indices must be a contiguous CUDA int32 tensor"
	);
	TORCH_CHECK(
		camera_indices.dim() == 1 && camera_indices.size(0) == screen_R.size(0),
		"camera_indices must have shape [number_of_rays]"
	);
	TORCH_CHECK(
		projected_gradient.is_cuda() && projected_gradient.is_contiguous() &&
		projected_gradient.scalar_type() == torch::kFloat32,
		"projected_gradient must be a contiguous CUDA float32 tensor"
	);
	TORCH_CHECK(
		projected_gradient.dim() == 3 && projected_gradient.size(2) == 2,
		"projected_gradient must have shape [number_of_cameras, number_of_Gaussians, 2]"
	);
	TORCH_CHECK(path_weight >= 0.0f, "path_weight must be non-negative");
	projected_screen_R = screen_R;
	projected_screen_D = screen_D;
	projected_camera_F = camera_F;
	projected_camera_indices = camera_indices;
	projected_gradient_buffer = projected_gradient;
	projected_gradient_path_weight = path_weight;
	projected_gradient_enabled = true;
}

pybind11::dict CPyOptiXFLARERenderer::GetProfilingStats() const {
	auto make_profile = [](const RendererLoopProfile &profile) {
		pybind11::dict result;
		pybind11::list active_rays;
		long long total_pass_rays = 0;
		for (int rays : profile.active_rays) {
			active_rays.append(rays);
		}
		for (size_t index = 0; index + 1 < profile.active_rays.size(); ++index) {
			total_pass_rays += profile.active_rays[index];
		}
		const int initial_rays = profile.active_rays.empty() ? 0 : profile.active_rays.front();
		result["passes"] = profile.active_rays.empty() ? 0 : profile.active_rays.size() - 1;
		result["setup_ms"] = profile.setup_ms;
		result["pass_setup_ms"] = profile.pass_setup_ms;
		result["optix_ms"] = profile.optix_ms;
		result["kernel_ms"] = profile.kernel_ms;
		result["scan_ms"] = profile.scan_ms;
		result["scatter_ms"] = profile.scatter_ms;
		result["reduce_ms"] = profile.reduce_ms;
		result["initial_rays"] = initial_rays;
		result["total_pass_rays"] = total_pass_rays;
		result["ray_pass_amplification"] = initial_rays > 0
			? static_cast<double>(total_pass_rays) / initial_rays : 0.0;
		result["active_rays"] = active_rays;
		return result;
	};

	pybind11::dict result;
	result["forward"] = make_profile(renderer.GetForwardProfile());
	result["backward"] = make_profile(renderer.GetBackwardProfile());
	return result;
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::SetGeometry(torch::Tensor &m, torch::Tensor &s, torch::Tensor &q, torch::Tensor &opacity, torch::Tensor &kappa) {
	float *m_ptr = (float *)m.data_ptr();
	float *s_ptr = (float *)s.data_ptr();
	float *q_ptr = (float *)q.data_ptr();
	float *opacity_ptr = (float *)opacity.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();
	c10::IntArrayRef sizes = m.sizes();
	renderer.SetGeometry(
		m_ptr, s_ptr, q_ptr, opacity_ptr, kappa_ptr,
		sizes[0]
	);
}

// *** *** *** *** ***

std::tuple<torch::Tensor, torch::Tensor> CPyOptiXFLARERenderer::Render(
	torch::Tensor &O, torch::Tensor &v, torch::Tensor &t_min,
	int size
) {
	float *O_ptr = (float *)O.data_ptr();
	float *v_ptr = (float *)v.data_ptr();
	float *t_min_ptr = (float *)t_min.data_ptr();

	const int64_t size1[] = {HIT_BUFFER_SIZE, size};
	torch::TensorOptions options;

	options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
	torch::Tensor t = torch::empty(size1, options);

	options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
	torch::Tensor indices = torch::empty(size1, options);

	float *t_ptr = (float *)t.data_ptr();
	int *indices_ptr = (int *)indices.data_ptr();

	renderer.Render(
		O_ptr, v_ptr, t_min_ptr,
		size,
		t_ptr, indices_ptr
	);

	return std::make_tuple(t, indices);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::GetMedianDepth_base(
	torch::Tensor &O,
	torch::Tensor &v,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold,

	torch::Tensor &depth_and_index
) {
	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	float2 *depth_and_index_ptr = (float2 *)depth_and_index.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.GetMedianDepth_base(
		O_ptr,
		v_ptr,

		size1[0], // number of rays

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		T_threshold,

		depth_and_index_ptr
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Forward_training_base(
	torch::Tensor &O,
	torch::Tensor &v,
	torch::Tensor &bitmap,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold,

	torch::Tensor &depth_reg_accums,
	float reg_a,
	float reg_b,

	torch::Tensor &depth_and_index,
	torch::Tensor &surface_normal,
	torch::Tensor &normal_reg_accums
) {
	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();
	float3 *bitmap_ptr = (float3 *)bitmap.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	float4 *depth_reg_accums_ptr = (float4 *)depth_reg_accums.data_ptr();

	float2 *depth_and_index_ptr = (float2 *)depth_and_index.data_ptr();
	float3 *surface_normal_ptr = (float3 *)surface_normal.data_ptr();
	float4 *normal_reg_accums_ptr = (float4 *)normal_reg_accums.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.Forward_training_base(
		O_ptr,
		v_ptr,
		bitmap_ptr,

		size1[0], // number of rays

		make_float3(bg_color_R, bg_color_G, bg_color_B),

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		T_threshold,

		depth_reg_accums_ptr,
		reg_a,
		reg_b,

		depth_and_index_ptr,
		surface_normal_ptr,
		normal_reg_accums_ptr
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Forward_inference_base(
	torch::Tensor &O,
	torch::Tensor &v,
	torch::Tensor &bitmap,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold
) {
	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();
	float3 *bitmap_ptr = (float3 *)bitmap.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.Forward_inference_base(
		O_ptr,
		v_ptr,
		bitmap_ptr,
		nullptr,
		nullptr,
		nullptr,

		size1[0], // number of rays

		make_float3(bg_color_R, bg_color_G, bg_color_B),

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		T_threshold
	);
}

void CPyOptiXFLARERenderer::Forward_inference_base_with_geometry(
	torch::Tensor &O,
	torch::Tensor &v,
	torch::Tensor &bitmap,
	torch::Tensor &normal,
	torch::Tensor &alpha,
	torch::Tensor &expected_depth_numerator,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold
) {
	c10::IntArrayRef size1 = O.sizes();
	renderer.Forward_inference_base(
		(float3 *)O.data_ptr(),
		(float3 *)v.data_ptr(),
		(float3 *)bitmap.data_ptr(),
		(float3 *)normal.data_ptr(),
		(float *)alpha.data_ptr(),
		(float *)expected_depth_numerator.data_ptr(),

		size1[0],
		make_float3(bg_color_R, bg_color_G, bg_color_B),

		(float3 *)m.data_ptr(),
		(float2 *)s.data_ptr(),
		(float4 *)q.data_ptr(),
		(float4 *)RGBA.data_ptr(),
		(float *)kappa.data_ptr(),

		T_threshold
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Backward_base(
	torch::Tensor &O,
	torch::Tensor &v,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	torch::Tensor &I,
	torch::Tensor &dL_dI,
	torch::Tensor &dL_dRGB,
	torch::Tensor &dL_dA,
	torch::Tensor &dL_d_kappa,
	torch::Tensor &dL_dm,
	torch::Tensor &dL_ds,
	torch::Tensor &dL_dq,

	float T_threshold,

	torch::Tensor &depth_reg_accums,
	torch::Tensor &depth_normal_reg_prefix_sums,
	float lambda_depth,
	float reg_a,
	float reg_b,

	torch::Tensor &depth_and_index,
	torch::Tensor &surface_normal,
	torch::Tensor &normal_reg_accums,
	float lambda_normal
) {
	float *pixel_error_ptr = nullptr;
	float *error_score_ptr = nullptr;
	float *visibility_score_ptr = nullptr;
	float path_weight = 0.0f;
	if (error_accumulation_enabled) {
		TORCH_CHECK(
			error_pixel_buffer.numel() == O.size(0),
			"pixel_error length must match the number of rays"
		);
		TORCH_CHECK(
			error_score_buffer.numel() == m.size(0),
			"error_score length must match the number of Gaussians"
		);
		TORCH_CHECK(
			visibility_score_buffer.numel() == m.size(0),
			"visibility_score length must match the number of Gaussians"
		);
		pixel_error_ptr = (float *)error_pixel_buffer.data_ptr();
		error_score_ptr = (float *)error_score_buffer.data_ptr();
		visibility_score_ptr = (float *)visibility_score_buffer.data_ptr();
		path_weight = error_path_weight;
	}
	error_accumulation_enabled = false;
	float3 *screen_R_ptr = nullptr;
	float3 *screen_D_ptr = nullptr;
	float3 *camera_F_ptr = nullptr;
	int *camera_indices_ptr = nullptr;
	float *projected_gradient_ptr = nullptr;
	float projected_path_weight = 0.0f;
	if (projected_gradient_enabled) {
		TORCH_CHECK(
			projected_screen_R.size(0) == O.size(0),
			"projected-gradient ray buffers must match the number of rays"
		);
		TORCH_CHECK(
			projected_gradient_buffer.size(1) == m.size(0),
			"projected-gradient Gaussian dimension must match m"
		);
		screen_R_ptr = (float3 *)projected_screen_R.data_ptr();
		screen_D_ptr = (float3 *)projected_screen_D.data_ptr();
		camera_F_ptr = (float3 *)projected_camera_F.data_ptr();
		camera_indices_ptr = (int *)projected_camera_indices.data_ptr();
		projected_gradient_ptr = (float *)projected_gradient_buffer.data_ptr();
		projected_path_weight = projected_gradient_path_weight;
	}
	projected_gradient_enabled = false;
	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	float3 *I_ptr = (float3 *)I.data_ptr();
	float3 *dL_dI_ptr = (float3 *)dL_dI.data_ptr();
	float *dL_dRGB_ptr = (float *)dL_dRGB.data_ptr();
	float *dL_dA_ptr = (float *)dL_dA.data_ptr();
	float *dL_d_kappa_ptr = (float *)dL_d_kappa.data_ptr();
	float *dL_dm_ptr = (float *)dL_dm.data_ptr();
	float *dL_ds_ptr = (float *)dL_ds.data_ptr();
	float *dL_dq_ptr = (float *)dL_dq.data_ptr();

	float4 *depth_reg_accums_ptr = (float4 *)depth_reg_accums.data_ptr();
	float4 *depth_normal_reg_prefix_sums_ptr = (float4 *)depth_normal_reg_prefix_sums.data_ptr();

	float2 *depth_and_index_ptr = (float2 *)depth_and_index.data_ptr();
	float3 *surface_normal_ptr = (float3 *)surface_normal.data_ptr();
	float4 *normal_reg_accums_ptr = (float4 *)normal_reg_accums.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.Backward_base(
		O_ptr,
		v_ptr,

		size1[0], // number of rays

		make_float3(bg_color_R, bg_color_G, bg_color_B),

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		I_ptr,
		dL_dI_ptr,
		dL_dRGB_ptr,
		dL_dA_ptr,
		dL_d_kappa_ptr,
		dL_dm_ptr,
		dL_ds_ptr,
		dL_dq_ptr,

		T_threshold,

		depth_reg_accums_ptr,
		depth_normal_reg_prefix_sums_ptr,
		lambda_depth,
		reg_a,
		reg_b,

		depth_and_index_ptr,
		surface_normal_ptr,
		normal_reg_accums_ptr,
		lambda_normal,

		pixel_error_ptr,
		error_score_ptr,
		visibility_score_ptr,
		path_weight,

		screen_R_ptr,
		screen_D_ptr,
		camera_F_ptr,
		camera_indices_ptr,
		projected_gradient_ptr,
		static_cast<int>(m.size(0)),
		projected_path_weight
	);
	error_pixel_buffer = torch::Tensor();
	error_score_buffer = torch::Tensor();
	visibility_score_buffer = torch::Tensor();
	projected_screen_R = torch::Tensor();
	projected_screen_D = torch::Tensor();
	projected_camera_F = torch::Tensor();
	projected_camera_indices = torch::Tensor();
	projected_gradient_buffer = torch::Tensor();
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::GetMedianDepth(
	torch::Tensor &conditioning_variable,
	torch::Tensor &features_P_hit_object,

	torch::Tensor &A1,
	torch::Tensor &b1,
	torch::Tensor &A2,
	torch::Tensor &b2,
	torch::Tensor &A3,
	torch::Tensor &b3,

	torch::Tensor &O,
	torch::Tensor &v,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold,

	torch::Tensor &depth_and_index
) {
	const int descriptor_dim = ValidateDescriptorLayout(conditioning_variable, A1);
	half2 *conditioning_variable_ptr = (half2 *)conditioning_variable.data_ptr();
	float *features_P_hit_object_ptr = (float *)features_P_hit_object.data_ptr();

	half *A1_ptr = (half *)A1.data_ptr();
	float *b1_ptr = (float *)b1.data_ptr();
	half *A2_ptr = (half *)A2.data_ptr();
	float *b2_ptr = (float *)b2.data_ptr();
	half *A3_ptr = (half *)A3.data_ptr();
	float *b3_ptr = (float *)b3.data_ptr();

	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	float2 *depth_and_index_ptr = (float2 *)depth_and_index.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.GetMedianDepth(
		conditioning_variable_ptr,
		features_P_hit_object_ptr,
		descriptor_dim,

		A1_ptr,
		b1_ptr,
		A2_ptr,
		b2_ptr,
		A3_ptr,
		b3_ptr,

		O_ptr,
		v_ptr,

		size1[0], // number of rays

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		T_threshold,

		depth_and_index_ptr
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Forward_training(
	torch::Tensor &conditioning_projection,
	torch::Tensor &features_P_hit_object,

	torch::Tensor &A1,
	torch::Tensor &b1,
	torch::Tensor &A2,
	torch::Tensor &b2,
	torch::Tensor &A3,
	torch::Tensor &b3,

	torch::Tensor &O,
	torch::Tensor &v,
	torch::Tensor &bitmap,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold,

	torch::Tensor &depth_reg_accums,
	float reg_a,
	float reg_b,

	torch::Tensor &depth_and_index,
	torch::Tensor &surface_normal,
	torch::Tensor &normal_reg_accums
) {
	ValidateProjectedTrainingLayout(conditioning_projection, A1);
	float *conditioning_projection_ptr = (float *)conditioning_projection.data_ptr();
	float *features_P_hit_object_ptr = (float *)features_P_hit_object.data_ptr();

	half *A1_ptr = (half *)A1.data_ptr();
	float *b1_ptr = (float *)b1.data_ptr();
	half *A2_ptr = (half *)A2.data_ptr();
	float *b2_ptr = (float *)b2.data_ptr();
	half *A3_ptr = (half *)A3.data_ptr();
	float *b3_ptr = (float *)b3.data_ptr();

	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();
	float3 *bitmap_ptr = (float3 *)bitmap.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	float4 *depth_reg_accums_ptr = (float4 *)depth_reg_accums.data_ptr();

	float2 *depth_and_index_ptr = (float2 *)depth_and_index.data_ptr();
	float3 *surface_normal_ptr = (float3 *)surface_normal.data_ptr();
	float4 *normal_reg_accums_ptr = (float4 *)normal_reg_accums.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.Forward_training(
		conditioning_projection_ptr,
		features_P_hit_object_ptr,

		A1_ptr,
		b1_ptr,
		A2_ptr,
		b2_ptr,
		A3_ptr,
		b3_ptr,

		O_ptr,
		v_ptr,
		bitmap_ptr,

		size1[0], // number of rays

		make_float3(bg_color_R, bg_color_G, bg_color_B),

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		T_threshold,

		depth_reg_accums_ptr,
		reg_a,
		reg_b,

		depth_and_index_ptr,
		surface_normal_ptr,
		normal_reg_accums_ptr
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Forward_inference(
	torch::Tensor &conditioning_variable,
	torch::Tensor &features_P_hit_object,

	torch::Tensor &A1,
	torch::Tensor &b1,
	torch::Tensor &A2,
	torch::Tensor &b2,
	torch::Tensor &A3,
	torch::Tensor &b3,

	torch::Tensor &O,
	torch::Tensor &v,
	torch::Tensor &bitmap,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold
) {
	const int descriptor_dim = ValidateDescriptorLayout(conditioning_variable, A1);
	half2 *conditioning_variable_ptr = (half2 *)conditioning_variable.data_ptr();
	float *features_P_hit_object_ptr = (float *)features_P_hit_object.data_ptr();

	half *A1_ptr = (half *)A1.data_ptr();
	float *b1_ptr = (float *)b1.data_ptr();
	half *A2_ptr = (half *)A2.data_ptr();
	float *b2_ptr = (float *)b2.data_ptr();
	half *A3_ptr = (half *)A3.data_ptr();
	float *b3_ptr = (float *)b3.data_ptr();

	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();
	float3 *bitmap_ptr = (float3 *)bitmap.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.Forward_inference(
		conditioning_variable_ptr,
		features_P_hit_object_ptr,
		descriptor_dim,

		A1_ptr,
		b1_ptr,
		A2_ptr,
		b2_ptr,
		A3_ptr,
		b3_ptr,

		O_ptr,
		v_ptr,
		bitmap_ptr,
		nullptr,
		nullptr,
		nullptr,

		size1[0], // number of rays

		make_float3(bg_color_R, bg_color_G, bg_color_B),

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		T_threshold,
		nullptr
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Forward_pca(
	torch::Tensor &conditioning_variable,
	torch::Tensor &features_P_hit_object,
	torch::Tensor &A1, torch::Tensor &b1, torch::Tensor &A2, torch::Tensor &b2,
	torch::Tensor &A3, torch::Tensor &b3, torch::Tensor &override_colors,
	torch::Tensor &O, torch::Tensor &v, torch::Tensor &bitmap,
	float bg_color_R, float bg_color_G, float bg_color_B,
	torch::Tensor &m, torch::Tensor &s, torch::Tensor &q,
	torch::Tensor &RGBA, torch::Tensor &kappa, float T_threshold
) {
	const int descriptor_dim = ValidateDescriptorLayout(conditioning_variable, A1);
	renderer.Forward_inference(
		(half2 *)conditioning_variable.data_ptr(), (float *)features_P_hit_object.data_ptr(),
		descriptor_dim,
		(half *)A1.data_ptr(), (float *)b1.data_ptr(),
		(half *)A2.data_ptr(), (float *)b2.data_ptr(),
		(half *)A3.data_ptr(), (float *)b3.data_ptr(),
		(float3 *)O.data_ptr(), (float3 *)v.data_ptr(), (float3 *)bitmap.data_ptr(),
		nullptr, nullptr, nullptr, O.sizes()[0],
		make_float3(bg_color_R, bg_color_G, bg_color_B),
		(float3 *)m.data_ptr(), (float2 *)s.data_ptr(), (float4 *)q.data_ptr(),
		(float4 *)RGBA.data_ptr(), (float *)kappa.data_ptr(), T_threshold,
		(float3 *)override_colors.data_ptr()
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Forward_inference_with_geometry(
	torch::Tensor &conditioning_variable,
	torch::Tensor &features_P_hit_object,

	torch::Tensor &A1,
	torch::Tensor &b1,
	torch::Tensor &A2,
	torch::Tensor &b2,
	torch::Tensor &A3,
	torch::Tensor &b3,

	torch::Tensor &O,
	torch::Tensor &v,
	torch::Tensor &bitmap,
	torch::Tensor &normal,
	torch::Tensor &alpha,
	torch::Tensor &expected_depth_numerator,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	float T_threshold
) {
	const int descriptor_dim = ValidateDescriptorLayout(conditioning_variable, A1);
	c10::IntArrayRef size1 = O.sizes();
	renderer.Forward_inference(
		(half2 *)conditioning_variable.data_ptr(),
		(float *)features_P_hit_object.data_ptr(),
		descriptor_dim,

		(half *)A1.data_ptr(),
		(float *)b1.data_ptr(),
		(half *)A2.data_ptr(),
		(float *)b2.data_ptr(),
		(half *)A3.data_ptr(),
		(float *)b3.data_ptr(),

		(float3 *)O.data_ptr(),
		(float3 *)v.data_ptr(),
		(float3 *)bitmap.data_ptr(),
		(float3 *)normal.data_ptr(),
		(float *)alpha.data_ptr(),
		(float *)expected_depth_numerator.data_ptr(),

		size1[0],
		make_float3(bg_color_R, bg_color_G, bg_color_B),

		(float3 *)m.data_ptr(),
		(float2 *)s.data_ptr(),
		(float4 *)q.data_ptr(),
		(float4 *)RGBA.data_ptr(),
		(float *)kappa.data_ptr(),

		T_threshold,
		nullptr
	);
}

// *** *** *** *** ***

void CPyOptiXFLARERenderer::Backward(
	torch::Tensor &conditioning_projection,
	torch::Tensor &features_P_hit_object,

	torch::Tensor &A1,
	torch::Tensor &b1,
	torch::Tensor &A2,
	torch::Tensor &b2,
	torch::Tensor &A3,
	torch::Tensor &b3,

	torch::Tensor &O,
	torch::Tensor &v,

	float bg_color_R, float bg_color_G, float bg_color_B,

	torch::Tensor &m,
	torch::Tensor &s,
	torch::Tensor &q,
	torch::Tensor &RGBA,
	torch::Tensor &kappa,

	torch::Tensor &I,
	torch::Tensor &dL_dI,
	torch::Tensor &dL_dRGB,
	torch::Tensor &dL_dA,
	torch::Tensor &dL_d_kappa,
	torch::Tensor &dL_dw3,
	torch::Tensor &dL_db3,
	torch::Tensor &dL_dw2,
	torch::Tensor &dL_db2,
	torch::Tensor &dL_dw1,
	torch::Tensor &dL_db1,
	torch::Tensor &dL_d_conditioning_projection,
	torch::Tensor &dL_d_deatures,
	torch::Tensor &dL_dm,
	torch::Tensor &dL_ds,
	torch::Tensor &dL_dq,

	float T_threshold,

	torch::Tensor &depth_reg_accums,
	torch::Tensor &depth_normal_reg_prefix_sums,
	float lambda_depth,
	float reg_a,
	float reg_b,

	torch::Tensor &depth_and_index,
	torch::Tensor &surface_normal,
	torch::Tensor &normal_reg_accums,
	float lambda_normal
) {
	float *pixel_error_ptr = nullptr;
	float *error_score_ptr = nullptr;
	float *visibility_score_ptr = nullptr;
	float path_weight = 0.0f;
	if (error_accumulation_enabled) {
		TORCH_CHECK(
			error_pixel_buffer.numel() == O.size(0),
			"pixel_error length must match the number of rays"
		);
		TORCH_CHECK(
			error_score_buffer.numel() == m.size(0),
			"error_score length must match the number of Gaussians"
		);
		TORCH_CHECK(
			visibility_score_buffer.numel() == m.size(0),
			"visibility_score length must match the number of Gaussians"
		);
		pixel_error_ptr = (float *)error_pixel_buffer.data_ptr();
		error_score_ptr = (float *)error_score_buffer.data_ptr();
		visibility_score_ptr = (float *)visibility_score_buffer.data_ptr();
		path_weight = error_path_weight;
	}
	error_accumulation_enabled = false;
	float3 *screen_R_ptr = nullptr;
	float3 *screen_D_ptr = nullptr;
	float3 *camera_F_ptr = nullptr;
	int *camera_indices_ptr = nullptr;
	float *projected_gradient_ptr = nullptr;
	float projected_path_weight = 0.0f;
	if (projected_gradient_enabled) {
		TORCH_CHECK(
			projected_screen_R.size(0) == O.size(0),
			"projected-gradient ray buffers must match the number of rays"
		);
		TORCH_CHECK(
			projected_gradient_buffer.size(1) == m.size(0),
			"projected-gradient Gaussian dimension must match m"
		);
		screen_R_ptr = (float3 *)projected_screen_R.data_ptr();
		screen_D_ptr = (float3 *)projected_screen_D.data_ptr();
		camera_F_ptr = (float3 *)projected_camera_F.data_ptr();
		camera_indices_ptr = (int *)projected_camera_indices.data_ptr();
		projected_gradient_ptr = (float *)projected_gradient_buffer.data_ptr();
		projected_path_weight = projected_gradient_path_weight;
	}
	projected_gradient_enabled = false;
	ValidateProjectedTrainingLayout(conditioning_projection, A1);
	TORCH_CHECK(
		dL_d_conditioning_projection.is_cuda() &&
		dL_d_conditioning_projection.is_contiguous() &&
		dL_d_conditioning_projection.scalar_type() == torch::kFloat32 &&
		dL_d_conditioning_projection.sizes() == conditioning_projection.sizes(),
		"dL_d_conditioning_projection must match conditioning_projection"
	);
	float *conditioning_projection_ptr = (float *)conditioning_projection.data_ptr();
	float *features_P_hit_object_ptr = (float *)features_P_hit_object.data_ptr();

	half *A1_ptr = (half *)A1.data_ptr();
	float *b1_ptr = (float *)b1.data_ptr();
	half *A2_ptr = (half *)A2.data_ptr();
	float *b2_ptr = (float *)b2.data_ptr();
	half *A3_ptr = (half *)A3.data_ptr();
	float *b3_ptr = (float *)b3.data_ptr();

	float3 *O_ptr = (float3 *)O.data_ptr();
	float3 *v_ptr = (float3 *)v.data_ptr();

	float3 *m_ptr = (float3 *)m.data_ptr();
	float2 *s_ptr = (float2 *)s.data_ptr();
	float4 *q_ptr = (float4 *)q.data_ptr();
	float4 *RGBA_ptr = (float4 *)RGBA.data_ptr();
	float *kappa_ptr = (float *)kappa.data_ptr();

	float3 *I_ptr = (float3 *)I.data_ptr();
	float3 *dL_dI_ptr = (float3 *)dL_dI.data_ptr();
	float *dL_dRGB_ptr = (float *)dL_dRGB.data_ptr();
	float *dL_dA_ptr = (float *)dL_dA.data_ptr();
	float *dL_d_kappa_ptr = (float *)dL_d_kappa.data_ptr();
	float *dL_dw3_ptr = (float *)dL_dw3.data_ptr();
	float *dL_db3_ptr = (float *)dL_db3.data_ptr();
	float *dL_dw2_ptr = (float *)dL_dw2.data_ptr();
	float *dL_db2_ptr = (float *)dL_db2.data_ptr();
	float *dL_dw1_ptr = (float *)dL_dw1.data_ptr();
	float *dL_db1_ptr = (float *)dL_db1.data_ptr();
	float *dL_d_conditioning_projection_ptr =
		(float *)dL_d_conditioning_projection.data_ptr();
	float *dL_d_deatures_ptr = (float *)dL_d_deatures.data_ptr();
	float *dL_dm_ptr = (float *)dL_dm.data_ptr();
	float *dL_ds_ptr = (float *)dL_ds.data_ptr();
	float *dL_dq_ptr = (float *)dL_dq.data_ptr();

	float4 *depth_reg_accums_ptr = (float4 *)depth_reg_accums.data_ptr();
	float4 *depth_normal_reg_prefix_sums_ptr = (float4 *)depth_normal_reg_prefix_sums.data_ptr();

	float2 *depth_and_index_ptr = (float2 *)depth_and_index.data_ptr();
	float3 *surface_normal_ptr = (float3 *)surface_normal.data_ptr();
	float4 *normal_reg_accums_ptr = (float4 *)normal_reg_accums.data_ptr();

	c10::IntArrayRef size1 = O.sizes();

	renderer.Backward(
		conditioning_projection_ptr,
		features_P_hit_object_ptr,

		A1_ptr,
		b1_ptr,
		A2_ptr,
		b2_ptr,
		A3_ptr,
		b3_ptr,

		O_ptr,
		v_ptr,

		size1[0], // number of rays

		make_float3(bg_color_R, bg_color_G, bg_color_B),

		m_ptr,
		s_ptr,
		q_ptr,
		RGBA_ptr,
		kappa_ptr,

		I_ptr,
		dL_dI_ptr,
		dL_dRGB_ptr,
		dL_dA_ptr,
		dL_d_kappa_ptr,
		dL_dw3_ptr,
		dL_db3_ptr,
		dL_dw2_ptr,
		dL_db2_ptr,
		dL_dw1_ptr,
		dL_db1_ptr,
		dL_d_conditioning_projection_ptr,
		dL_d_deatures_ptr,
		dL_dm_ptr,
		dL_ds_ptr,
		dL_dq_ptr,

		T_threshold,

		depth_reg_accums_ptr,
		depth_normal_reg_prefix_sums_ptr,
		lambda_depth,
		reg_a,
		reg_b,

		depth_and_index_ptr,
		surface_normal_ptr,
		normal_reg_accums_ptr,
		lambda_normal,

		pixel_error_ptr,
		error_score_ptr,
		visibility_score_ptr,
		path_weight,

		screen_R_ptr,
		screen_D_ptr,
		camera_F_ptr,
		camera_indices_ptr,
		projected_gradient_ptr,
		static_cast<int>(m.size(0)),
		projected_path_weight
	);
	error_pixel_buffer = torch::Tensor();
	error_score_buffer = torch::Tensor();
	visibility_score_buffer = torch::Tensor();
	projected_screen_R = torch::Tensor();
	projected_screen_D = torch::Tensor();
	projected_camera_F = torch::Tensor();
	projected_camera_indices = torch::Tensor();
	projected_gradient_buffer = torch::Tensor();
}
