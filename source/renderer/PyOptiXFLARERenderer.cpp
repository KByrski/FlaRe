#ifdef _WIN32
	#define NOMINMAX

	#include "framework.h"
#endif

#include "CPyOptiXFLARERenderer.h"
#include "GenerateRays.h"

// *** *** *** *** ***

PYBIND11_MODULE(PYOPTIXFLARERENDERER, m) {
	m.doc() = "Python OptiX FLARE Renderer";

	// *********************************************************************************************

	pybind11::class_<CPyOptiXFLARERenderer>(m, "CPyOptiXFLARERenderer")
		.def(pybind11::init<int, float, int>(),
			py::arg("number_of_sides"),
			py::arg("chi_square_squared_radius"),
			py::arg("max_batch_size")
		)
		.def("SetGeometry", &CPyOptiXFLARERenderer::SetGeometry, "Sets the means, scales and the quaternions of the Gaussians")
		.def("SetProfilingEnabled", &CPyOptiXFLARERenderer::SetProfilingEnabled, "Enables detailed renderer timing")
		.def(
			"SetLearnedOpacityEnabled",
			&CPyOptiXFLARERenderer::SetLearnedOpacityEnabled,
			"Enables the decoder opacity multiplier; when disabled, explicit Gaussian opacity is used alone"
		)
		.def(
			"SetLearnedOpacityParameters",
			&CPyOptiXFLARERenderer::SetLearnedOpacityParameters,
			"Sets learned-opacity curriculum weight and identity regularization strength"
		)
		.def(
			"SetLearnedColorWeight",
			&CPyOptiXFLARERenderer::SetLearnedColorWeight,
			"Blends the RGB decoder multiplier from neutral one (0) to fully learned (1)"
		)
		.def(
			"SetBoundedResidualColorEnabled",
			&CPyOptiXFLARERenderer::SetBoundedResidualColorEnabled,
			"Uses an exp(log(2) * tanh(x)) RGB multiplier bounded to (0.5, 2.0)"
		)
		.def(
			"SetUVGeometryGradientsEnabled",
			&CPyOptiXFLARERenderer::SetUVGeometryGradientsEnabled,
			"False keeps the LUT gradient with respect to (u, v) out of the m, s, q gradients"
		)
		.def(
			"SetReuseForwardHits",
			&CPyOptiXFLARERenderer::SetReuseForwardHits,
			"Backward replays the hits stored by Forward_training instead of tracing again"
		)
		.def(
			"SetDecoderGradientsEnabled",
			&CPyOptiXFLARERenderer::SetDecoderGradientsEnabled,
			"False (frozen decoder): Backward leaves the decoder weight and LUT feature gradients untouched"
		)
		.def(
			"SetAppearanceCorrection",
			&CPyOptiXFLARERenderer::SetAppearanceCorrection,
			"Editing: per-primitive [N, 16] texture-coordinate matrix A and view-direction rotation used by Forward_inference"
		)
		.def(
			"SetPiecewiseCorrection",
			&CPyOptiXFLARERenderer::SetPiecewiseCorrection,
			"Editing: per-primitive [N, 32] piecewise-affine map (8 wedge inverses) used by Forward_inference for texture and footprint"
		)
		.def(
			"ClearPiecewiseCorrection",
			&CPyOptiXFLARERenderer::ClearPiecewiseCorrection,
			"Removes the piecewise-affine edit map"
		)
		.def(
			"ClearAppearanceCorrection",
			&CPyOptiXFLARERenderer::ClearAppearanceCorrection,
			"Removes the per-primitive appearance correction (identity)"
		)
		.def("GetProfilingStats", &CPyOptiXFLARERenderer::GetProfilingStats, "Returns detailed forward/backward timing")
		.def(
			"SetErrorAccumulationBuffers",
			&CPyOptiXFLARERenderer::SetErrorAccumulationBuffers,
			"Accumulates weighted per-pixel error during the next backward call"
		)
		.def(
			"SetProjectedGradientBuffers",
			&CPyOptiXFLARERenderer::SetProjectedGradientBuffers,
			"Accumulates camera-separated projected center gradients during the next backward call"
		)
		.def("Render", &CPyOptiXFLARERenderer::Render, "Computes the t parameters and the indices of the Gaussians intersected by the rays")
		.def("GetMedianDepth_base",
			&CPyOptiXFLARERenderer::GetMedianDepth_base,
			"Gets the transmittance-median depth and primitive index for the base model"
		)
		
		.def("Forward_training_base",
			&CPyOptiXFLARERenderer::Forward_training_base,
			"Renders the image for the base model training phase"
		)
		.def("Forward_inference_base",
			&CPyOptiXFLARERenderer::Forward_inference_base,
			"Renders the image for the base model inference phase"
		)
		.def("Forward_inference_base_with_geometry",
			&CPyOptiXFLARERenderer::Forward_inference_base_with_geometry,
			"Renders base RGB, alpha, expected depth, and composited normals"
		)
		.def("Backward_base",
			&CPyOptiXFLARERenderer::Backward_base,
			"Computes the base model gradient"
		)

		.def("GetMedianDepth",
			&CPyOptiXFLARERenderer::GetMedianDepth,
			"Gets the transmittance-median depth and primitive index for FlaRe"
		)
		.def("Forward_training",
			&CPyOptiXFLARERenderer::Forward_training,
			"Renders the image for the training phase"
		)
		.def("Forward_inference",
			&CPyOptiXFLARERenderer::Forward_inference,
			"Renders the image for the inference phase"
		)
		.def("Forward_pca",
			&CPyOptiXFLARERenderer::Forward_pca,
			"Renders PCA colors for per-Gaussian appearance embeddings"
		)
		.def("Forward_inference_with_geometry",
			&CPyOptiXFLARERenderer::Forward_inference_with_geometry,
			"Renders FlaRe RGB, alpha, expected depth, and composited normals"
		)
		.def("Backward",
			&CPyOptiXFLARERenderer::Backward,
			"Computes the gradient"
		);

	// *********************************************************************************************

	m.def("GenerateRays", &GenerateRays, "Generates the direction vectors of the rays");
}
