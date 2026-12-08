#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the 3DGS_LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

# Training options. The defaults below are the FlaRe configuration used for the
# novel-view-synthesis benchmarks of the paper. Presets in arguments/configs/
# list only the options that differ from it (mesh extraction, NeRF Synthetic).

from argparse import ArgumentParser, BooleanOptionalAction
import json
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action=BooleanOptionalAction)
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action=BooleanOptionalAction)
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class EssentialParams(ParamGroup):
    def __init__(self, parser):
        self.source_path = ""
        self.model_path = ""
        self.start_iter = 0
        self.end_iter = 30000
        # Stop after this many consecutive test evaluations (every 1000
        # iterations) without a new best checkpoint; 0 disables early stopping.
        self.early_stopping_patience = 3
        self.seed = 0
        # Optional linear base-to-FlaRe warmup. The default (0 -> 1) disables
        # it and trains the full FlaRe model from the first step.
        self.warmup_start_iter = 0
        self.warmup_end_iter = 1
        self.resolution = 1
        self.bg_color_R = 0.0
        self.bg_color_G = 0.0
        self.bg_color_B = 0.0
        self.t_near = 0.1
        self.t_far = 1000.0
        self.images = "images"
        self.data_device = "cuda"
        super().__init__(parser, "Essential parameters")

class ArchitectureParams(ParamGroup):
    def __init__(self, parser):
        # Dimension D of the per-primitive descriptor z_i. The CUDA MLP
        # consumes 8 LUT features, 24 view-direction features and z_i.
        self.descriptor_dim = 48
        super().__init__(parser, "Architecture parameters")

class PerformanceParams(ParamGroup):
    def __init__(self, parser):
        # Random background behind transparent training pixels (NeRF
        # Synthetic); only active when the images carry an alpha channel.
        self.random_background = False
        # Opaque photographs: with this probability per iteration, composite
        # the rendering over a random gray instead of the fixed background,
        # which exposes residual transmittance. -1 keeps it for the whole run.
        self.opaque_random_background = True
        self.opaque_random_background_probability = 0.5
        self.opaque_random_background_min = 0.2
        self.opaque_random_background_max = 0.8
        self.opaque_random_background_end_iter = -1
        self.number_of_sides = 8
        self.initial_conditioning_std = 0.01
        self.initial_opacity = 0.01
        self.initial_k = 1.01
        self.ray_termination_T_threshold_training = 0.0001
        self.ray_termination_T_threshold_inference = 0.01
        # Paper: the decoder's colour modulation is held at one through start
        # and blended linearly to the decoder prediction at end. A start beyond
        # end_iter keeps it at one (the w/o-decoder ablation).
        self.radiance_color_transition_start_iter = 500
        self.radiance_color_transition_end_iter = 2000
        self.opacity_threshold_for_Gauss_removal = 0.005
        self.densification_frequency = 100
        self.densification_start_iter = 500
        self.densification_end_iter = 20000
        # Paper: densification candidates are selected by the screen-space
        # positional gradient of an auxiliary 3DGS rasterization (gsplat),
        # accumulated over the last `window` iterations before every event.
        self.gsplat_densification_window = 100
        self.gsplat_densification_grad_threshold = 0.0002
        self.gsplat_densification_dssim_weight = 0.2
        # Thickness of the planar primitives in the auxiliary rasterizer,
        # relative to their in-plane scale.
        self.gsplat_densification_normal_scale_ratio = 0.01
        # Selected primitives below this fraction of the scene extent are
        # cloned, larger ones are split along their longer axis.
        self.densification_clone_scale_ratio = 0.01
        # Paper: fixed primitive budgets used by the primitive-reduction study.
        self.max_Gaussians_per_model = 3000000
        self.min_s_norm_threshold_for_Gauss_removal = 0.0001
        self.min_s_coef_clipping_threshold = 0.0001
        # Maximum Gaussian scale as a fraction of the camera-derived scene radius.
        self.max_s_coef_clipping_threshold = 0.1
        # Paper: depth distortion (2DGS), normal consistency (mesh
        # configurations only) and the scale regularizer L_s.
        self.reg_depth_lambda = 0.0001
        self.reg_depth_start_iter = 0
        self.reg_normal_lambda = 0.0
        self.reg_normal_start_iter = 7000
        self.reg_normal_ramp_iters = 3000
        self.reg_normal_depth_edge_threshold = 0.02
        self.reg_scale_lambda = 0.001
        super().__init__(parser, "Performance parameters")

class LearningParams(ParamGroup):
    def __init__(self, parser):
        self.lr_RGB = 0.005
        self.lr_RGB_exp_decay_coef = -0.000086643
        self.lr_RGB_final = 0.001
        self.lr_A = 0.05
        self.lr_A_exp_decay_coef = -0.000086643
        self.lr_A_final = 0.025
        self.lr_k = 0.1
        self.lr_k_exp_decay_coef = -0.000086643
        self.lr_k_final = 0.1
        self.lr_w1_uv = 0.0125
        self.lr_w1_uv_exp_decay_coef = -0.000086643
        self.lr_w1_uv_final = 0.001
        self.lr_w1_v = 0.03
        self.lr_w1_v_exp_decay_coef = -0.000086643
        self.lr_w1_v_final = 0.001
        # Angular bandwidth of the decoder's view input. Level l enables the
        # sin/cos(pi * 2^l * d) features; -1 removes view dependence
        # (the w/o-view-direction ablation).
        self.view_encoding_max_level = 1
        # Local-coordinate input of the decoder. False zeroes the LUT branch of
        # the first layer (w1_uv), so the decoded color no longer varies across
        # a primitive's footprint (the w/o-(u, v) ablation).
        self.uv_encoding_enabled = True
        # Gradient of the LUT texture with respect to (u, v), propagated to the
        # primitive's centre, scales and rotation. Stopped by default, so
        # appearance cannot move the geometry; the mesh and stylization
        # presets enable it.
        self.uv_geometry_gradient = False
        self.lr_w1_conditioning = 0.0015
        self.lr_w1_conditioning_exp_decay_coef = -0.000086643
        self.lr_w1_conditioning_final = 0.001
        self.lr_b1 = 0.00475
        self.lr_b1_exp_decay_coef = -0.000086643
        self.lr_b1_final = 0.001
        self.lr_w2 = 0.005
        self.lr_w2_exp_decay_coef = -0.000086643
        self.lr_w2_final = 0.001
        self.lr_b2 = 0.005
        self.lr_b2_exp_decay_coef = -0.000086643
        self.lr_b2_final = 0.001
        self.lr_w3 = 0.005
        self.lr_w3_exp_decay_coef = -0.000086643
        self.lr_w3_final = 0.001
        self.lr_b3 = 0.005
        self.lr_b3_exp_decay_coef = -0.000086643
        self.lr_b3_final = 0.001
        self.lr_conditioning = 0.005
        self.lr_conditioning_exp_decay_coef = -0.000086643
        self.lr_conditioning_final = 0.005
        # Paper: the shared LUT and decoder weights are frozen after this
        # iteration while the descriptors and primitives keep training.
        # Negative keeps the decoder trainable for the whole run.
        self.decoder_freeze_iter = 3000
        # Paper: per-camera exposure correction exp(g_j) * c + b_j. Test-camera
        # parameters are interpolated from neighboring training poses only.
        self.camera_exposure_enabled = True
        self.camera_exposure_lr = 0.001
        self.camera_exposure_gain_l2 = 0.01
        self.camera_exposure_bias_l2 = 0.01
        self.camera_exposure_smoothness = 0.01
        self.camera_exposure_neighbors = 4
        self.camera_exposure_orientation_weight = 0.25
        self.camera_exposure_max_log_gain = 0.5
        self.camera_exposure_max_bias = 0.25
        self.lr_features = 0.005
        self.lr_features_exp_decay_coef = -0.000086643
        self.lr_features_final = 0.005
        self.lr_m = 0.0025
        self.lr_m_exp_decay_coef = -0.000150000
        self.lr_m_final = 0.000001189614075
        self.lr_s = 0.0396538025
        self.lr_s_exp_decay_coef = -0.000086643
        self.lr_s_final = 0.0396538025
        self.lr_q = 0.01
        self.lr_q_exp_decay_coef = -0.000086643
        self.lr_q_final = 0.001
        super().__init__(parser, "Learning parameters")

class ApplicationParams(ParamGroup):
    def __init__(self, parser):
        self.real_time_preview = False
        self.preview_resolution_scale = 1.0
        self.preview_frequency = 10
        # Run the full cyclic gc.collect() every N iterations.
        self.gc_collect_interval = 100
        # Return PyTorch's cached GPU memory to the driver every N iterations.
        self.cuda_empty_cache_interval = 1
        # When the FlaRe model is rendered on all training views (only for
        # PSNR_train_FlaRe.txt and FPS_train_FlaRe.txt): at "every"
        # evaluation, only at the "final" one, or "never".
        self.train_view_evaluation = "final"
        # Keep the best checkpoint as of every N iterations as
        # best_at_<N>.checkpoint (0 = off). Must be a multiple of 1000.
        self.best_checkpoint_snapshot_interval = 5000
        super().__init__(parser, "Application parameters")

CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
NO_CONFIG_VALUES = ("", "none")

def _cli_provided_dests(parser: ArgumentParser, argv):
    provided = set()
    for action in parser._actions:
        for opt in action.option_strings:
            if opt in argv:
                provided.add(action.dest)
                break
            prefix = opt + "="
            if any(a.startswith(prefix) for a in argv):
                provided.add(action.dest)
                break
    return provided

def resolve_config_path(config_arg: str):
    if not config_arg or config_arg.lower() in NO_CONFIG_VALUES:
        return None
    if os.path.isfile(config_arg):
        return os.path.abspath(config_arg)
    name = config_arg
    if not name.endswith(".json"):
        name = name + ".json"
    candidate = os.path.join(CONFIGS_DIR, name)
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(
        "Config not found: {!r} (looked for file path and {})".format(config_arg, candidate)
    )

def load_config_overrides(config_arg: str):
    path = resolve_config_path(config_arg)
    if path is None:
        return {}, None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Config must be a JSON object: {}".format(path))
    return data, path

def parse_args_with_config(parser: ArgumentParser, argv=None):
    """Merge priority (highest last / wins): .py defaults < --config JSON < explicit CLI flags."""
    if argv is None:
        argv = sys.argv[1:]
    parser.add_argument(
        "--config",
        default="none",
        type=str,
        help="JSON preset name or path under arguments/configs/ (overrides the defaults; "
             "explicit CLI flags still win). Default: none (the paper's NVS configuration).",
    )
    args = parser.parse_args(argv)
    provided = _cli_provided_dests(parser, argv)
    if args.config.lower() not in NO_CONFIG_VALUES:
        overrides, path = load_config_overrides(args.config)
        unknown = [k for k in overrides if not hasattr(args, k)]
        if unknown:
            raise ValueError(
                "Unknown keys in config {}: {}".format(path, ", ".join(sorted(unknown)))
            )
        applied = []
        skipped_cli = []
        for key, value in overrides.items():
            if key in provided:
                skipped_cli.append(key)
                continue
            setattr(args, key, value)
            applied.append(key)
        print("Loaded config: {}".format(path))
        if applied:
            print("  applied from config: {}".format(", ".join(sorted(applied))))
        if skipped_cli:
            print("  kept CLI over config: {}".format(", ".join(sorted(skipped_cli))))
    return args
