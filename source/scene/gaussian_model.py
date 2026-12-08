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

import math
import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.random_utils import torch_generator
from utils.descriptor_utils import SUPPORTED_DESCRIPTOR_DIMS, validate_descriptor_dim

class GaussianModel:

    """def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize"""

    # ### ### ### ### ###

    def __init__(self, descriptor_dim=96, seed=0): #, sh_degree : int):
        """self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()"""
        
        self.descriptor_dim = validate_descriptor_dim(descriptor_dim)
        descriptor_dim = self.descriptor_dim
        self.seed = int(seed)
        self.densification_birth_iteration = None

        # Paper: "Global auto-decoder". The first layer consumes 8 LUT features,
        # the view-direction encoding and a per-primitive descriptor z_i. w1_v has
        # room for four frequency levels (24 inputs); view_encoding_max_level = 1
        # uses pi and 2*pi (12 inputs) and keeps the other columns at zero.
        # added
        self.w1_uv = torch.empty(64, 8, dtype=torch.float32, device="cuda")
        self.w1_v = torch.empty(64, 24, dtype=torch.float32, device="cuda")
        self.w1_conditioning = torch.empty(64, descriptor_dim, dtype=torch.float32, device="cuda")
        self.b1 = torch.zeros(64, dtype=torch.float32, device="cuda")
        self.w2 = torch.empty(64, 64, dtype=torch.float32, device="cuda")
        self.b2 = torch.zeros(64, dtype=torch.float32, device="cuda")
        self.w3 = torch.empty(16, 64, dtype=torch.float32, device="cuda")
        self.b3 = torch.zeros(16, dtype=torch.float32, device="cuda")
        # Paper: "LUT-Encoding". Four 2D grids with two features per vertex:
        # 2 * (16^2 + 25^2 + 40^2 + 64^2) = 13,154 trainable values.
        self.features = torch.empty(13154, dtype=torch.float32, device="cuda")
        # ### ### ### ### ###
        
        torch.nn.init.kaiming_normal_(
            self.w1_uv, mode='fan_in', nonlinearity='relu',
            generator=torch_generator(self.seed, "w1_uv", "cuda"))
        torch.nn.init.kaiming_normal_(
            self.w1_v, mode='fan_in', nonlinearity='relu',
            generator=torch_generator(self.seed, "w1_view", "cuda"))
        # Generate a dimension-independent 96D master tensor and take a prefix.
        # The common coordinates therefore contain the same standard-normal
        # samples for every descriptor ablation. The dimension-dependent
        # Kaiming scale preserves equal initial contribution variance.
        descriptor_master = torch.randn(
            (64, 96), dtype=torch.float32, device="cuda",
            generator=torch_generator(self.seed, "w1_descriptor", "cuda"),
        )
        self.w1_conditioning.copy_(
            descriptor_master[:, :descriptor_dim]
            * math.sqrt(2.0 / descriptor_dim)
        )
        del descriptor_master
        torch.nn.init.kaiming_normal_(
            self.w2, mode='fan_in', nonlinearity='relu',
            generator=torch_generator(self.seed, "w2", "cuda"))
        torch.nn.init.kaiming_normal_(
            self.w3, mode='fan_in', nonlinearity='relu',
            generator=torch_generator(self.seed, "w3", "cuda"))
        torch.nn.init.uniform_(
            self.features, a=-1e-4, b=1e-4,
            generator=torch_generator(self.seed, "lut", "cuda"))
        with torch.no_grad():
            self.w1_uv *= 0.1
            self.w1_v *= 0.1
            self.w1_conditioning *= 0.1
            self.w2 *= 0.1
            self.w3 *= 0.1
        # ### ### ### ### ###
        
        self.iteration = 0
        self.training_time = 0.0
    # ### ### ### ### ###

    """def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1"""

    #def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
    def create_from_pcd(self, pp, pcd : BasicPointCloud, spatial_lr_scale : float): # added
        """self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")"""
        
        # ### ### ### ### ###
        
        opacity_initial_multiplier = float(
            getattr(pp, "radiance_opacity_initial_multiplier", -1.0)
        )
        if opacity_initial_multiplier != -1.0:
            if not 0.0 < opacity_initial_multiplier < 1.0:
                raise ValueError(
                    "radiance_opacity_initial_multiplier must be -1 "
                    "(historical initialization) or lie in (0, 1)"
                )
            # The fourth decoder output is alpha_MLP. Start from a spatially
            # and view-independent near-identity multiplier instead of a
            # random field centered around sigmoid(0)=0.5.
            with torch.no_grad():
                self.w3[3].zero_()
                self.b3[3] = torch.logit(torch.tensor(
                    opacity_initial_multiplier,
                    dtype=self.b3.dtype,
                    device=self.b3.device,
                ))

        # added
        self.number_of_Gaussians = pcd.points.shape[0]
        # Paper: each planar primitive carries a compact local-radiance
        # descriptor z_i, decoded by the single network shared by the scene.
        descriptor_master = torch.randn(
            (self.number_of_Gaussians, 96),
            dtype=torch.float32,
            device="cuda",
            generator=torch_generator(self.seed, "descriptors", "cuda"),
        )
        self.conditioning_variable = (
            descriptor_master[:, :self.descriptor_dim]
            * pp.initial_conditioning_std
        ).contiguous()
        del descriptor_master
        # Paper: trainable primitive parameters c_const, alpha_const, kappa,
        # center mu, two tangent-plane log-scales, and rotation quaternion.
        self.RGB = torch.tensor(np.asarray(pcd.colors)).float().cuda();
        self.A = torch.logit(torch.full((self.number_of_Gaussians, 1), pp.initial_opacity, dtype=torch.float32, device="cuda"))
        self.k = torch.full((self.number_of_Gaussians, 1), pp.initial_k, dtype=torch.float32, device="cuda")
        # Store raw kappa so the renderer can enforce kappa = 1 + softplus(k).
        self.k = (self.k - 1.0) + torch.log(-torch.expm1(-self.k + 1.0)); # inverse softplus
        
        self.m = torch.tensor(np.asarray(pcd.points)).float().cuda()
        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        initial_scales = torch.sqrt(dist2)
        self.s = torch.log(initial_scales)[...,None].repeat(1, 2)
        self.q = torch.randn(
            self.number_of_Gaussians, 4, dtype=torch.float32, device="cuda",
            generator=torch_generator(self.seed, "geometry_rotation", "cuda"),
        )
        self.q = torch.nn.functional.normalize(self.q, dim=1)
    # ### ### ### ### ###

    def training_setup(self, training_args):
        """self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)"""
                                                    
        # ### ### ### ### ###
        
        # added
        self.w1_uv.requires_grad_(True)
        self.w1_v.requires_grad_(True)
        self.w1_conditioning.requires_grad_(True)
        self.b1.requires_grad_(True)
        self.w2.requires_grad_(True)
        self.b2.requires_grad_(True)
        self.w3.requires_grad_(True)
        self.b3.requires_grad_(True)
        self.features.requires_grad_(True)
        self.conditioning_variable.requires_grad_(True)
        self.RGB.requires_grad_(True)
        self.A.requires_grad_(True)
        self.k.requires_grad_(True)
        self.m.requires_grad_(True)
        self.s.requires_grad_(True)
        self.q.requires_grad_(True)
        # ### ### ### ### ###

        if (training_args.lr_RGB_exp_decay_coef <= 0.0):
            lr_RGB_current = float(np.maximum(training_args.lr_RGB * np.exp(training_args.lr_RGB_exp_decay_coef * self.iteration), training_args.lr_RGB_final))
        else:
            lr_RGB_current = float(np.minimum(training_args.lr_RGB * np.exp(training_args.lr_RGB_exp_decay_coef * self.iteration), training_args.lr_RGB_final))
        if (training_args.lr_A_exp_decay_coef <= 0.0):
            lr_A_current = float(np.maximum(training_args.lr_A * np.exp(training_args.lr_A_exp_decay_coef * self.iteration), training_args.lr_A_final))
        else:
            lr_A_current = float(np.minimum(training_args.lr_A * np.exp(training_args.lr_A_exp_decay_coef * self.iteration), training_args.lr_A_final))
        if (training_args.lr_k_exp_decay_coef <= 0.0):
            lr_k_current = float(np.maximum(training_args.lr_k * np.exp(training_args.lr_k_exp_decay_coef * self.iteration), training_args.lr_k_final))
        else:
            lr_k_current = float(np.minimum(training_args.lr_k * np.exp(training_args.lr_k_exp_decay_coef * self.iteration), training_args.lr_k_final))
        if (training_args.lr_w1_uv_exp_decay_coef <= 0.0):
            lr_w1_uv_current = float(np.maximum(training_args.lr_w1_uv * np.exp(training_args.lr_w1_uv_exp_decay_coef * self.iteration), training_args.lr_w1_uv_final))
        else:
            lr_w1_uv_current = float(np.minimum(training_args.lr_w1_uv * np.exp(training_args.lr_w1_uv_exp_decay_coef * self.iteration), training_args.lr_w1_uv_final))
        if (training_args.lr_w1_v_exp_decay_coef <= 0.0):
            lr_w1_v_current = float(np.maximum(training_args.lr_w1_v * np.exp(training_args.lr_w1_v_exp_decay_coef * self.iteration), training_args.lr_w1_v_final))
        else:
            lr_w1_v_current = float(np.minimum(training_args.lr_w1_v * np.exp(training_args.lr_w1_v_exp_decay_coef * self.iteration), training_args.lr_w1_v_final))
        if (training_args.lr_w1_conditioning_exp_decay_coef <= 0.0):
            lr_w1_conditioning_current = float(np.maximum(training_args.lr_w1_conditioning * np.exp(training_args.lr_w1_conditioning_exp_decay_coef * self.iteration), training_args.lr_w1_conditioning_final))
        else:
            lr_w1_conditioning_current = float(np.minimum(training_args.lr_w1_conditioning * np.exp(training_args.lr_w1_conditioning_exp_decay_coef * self.iteration), training_args.lr_w1_conditioning_final))
        if (training_args.lr_b1_exp_decay_coef <= 0.0):
            lr_b1_current = float(np.maximum(training_args.lr_b1 * np.exp(training_args.lr_b1_exp_decay_coef * self.iteration), training_args.lr_b1_final))
        else:
            lr_b1_current = float(np.minimum(training_args.lr_b1 * np.exp(training_args.lr_b1_exp_decay_coef * self.iteration), training_args.lr_b1_final))
        if (training_args.lr_w2_exp_decay_coef <= 0.0):
            lr_w2_current = float(np.maximum(training_args.lr_w2 * np.exp(training_args.lr_w2_exp_decay_coef * self.iteration), training_args.lr_w2_final))
        else:
            lr_w2_current = float(np.minimum(training_args.lr_w2 * np.exp(training_args.lr_w2_exp_decay_coef * self.iteration), training_args.lr_w2_final))
        if (training_args.lr_b2_exp_decay_coef <= 0.0):
            lr_b2_current = float(np.maximum(training_args.lr_b2 * np.exp(training_args.lr_b2_exp_decay_coef * self.iteration), training_args.lr_b2_final))
        else:
            lr_b2_current = float(np.minimum(training_args.lr_b2 * np.exp(training_args.lr_b2_exp_decay_coef * self.iteration), training_args.lr_b2_final))
        if (training_args.lr_w3_exp_decay_coef <= 0.0):
            lr_w3_current = float(np.maximum(training_args.lr_w3 * np.exp(training_args.lr_w3_exp_decay_coef * self.iteration), training_args.lr_w3_final))
        else:
            lr_w3_current = float(np.minimum(training_args.lr_w3 * np.exp(training_args.lr_w3_exp_decay_coef * self.iteration), training_args.lr_w3_final))
        if (training_args.lr_b3_exp_decay_coef <= 0.0):
            lr_b3_current = float(np.maximum(training_args.lr_b3 * np.exp(training_args.lr_b3_exp_decay_coef * self.iteration), training_args.lr_b3_final))
        else:
            lr_b3_current = float(np.minimum(training_args.lr_b3 * np.exp(training_args.lr_b3_exp_decay_coef * self.iteration), training_args.lr_b3_final))
        if (training_args.lr_conditioning_exp_decay_coef <= 0.0):
            lr_conditioning_current = float(np.maximum(training_args.lr_conditioning * np.exp(training_args.lr_conditioning_exp_decay_coef * self.iteration), training_args.lr_conditioning_final))
        else:
            lr_conditioning_current = float(np.minimum(training_args.lr_conditioning * np.exp(training_args.lr_conditioning_exp_decay_coef * self.iteration), training_args.lr_conditioning_final))
        if (training_args.lr_features_exp_decay_coef <= 0.0):
            lr_features_current = float(np.maximum(training_args.lr_features * np.exp(training_args.lr_features_exp_decay_coef * self.iteration), training_args.lr_features_final))
        else:
            lr_features_current = float(np.minimum(training_args.lr_features * np.exp(training_args.lr_features_exp_decay_coef * self.iteration), training_args.lr_features_final))
        if (training_args.lr_m_exp_decay_coef <= 0.0):
            lr_m_current = float(np.maximum(training_args.lr_m * np.exp(training_args.lr_m_exp_decay_coef * self.iteration), training_args.lr_m_final))
        else:
            lr_m_current = float(np.minimum(training_args.lr_m * np.exp(training_args.lr_m_exp_decay_coef * self.iteration), training_args.lr_m_final))
        if (training_args.lr_s_exp_decay_coef <= 0.0):
            lr_s_current = float(np.maximum(training_args.lr_s * np.exp(training_args.lr_s_exp_decay_coef * self.iteration), training_args.lr_s_final))
        else:
            lr_s_current = float(np.minimum(training_args.lr_s * np.exp(training_args.lr_s_exp_decay_coef * self.iteration), training_args.lr_s_final))
        if (training_args.lr_q_exp_decay_coef <= 0.0):
            lr_q_current = float(np.maximum(training_args.lr_q * np.exp(training_args.lr_q_exp_decay_coef * self.iteration), training_args.lr_q_final))
        else:
            lr_q_current = float(np.minimum(training_args.lr_q * np.exp(training_args.lr_q_exp_decay_coef * self.iteration), training_args.lr_q_final))
        # ### ### ### ### ###

        param_group = [
            {'params': [self.RGB], 'lr': lr_RGB_current},                            # 0
            {'params': [self.A], 'lr': lr_A_current},                                # 1
            {'params': [self.k], 'lr': lr_k_current},                                # 2
            {'params': [self.w1_uv], 'lr': lr_w1_uv_current},                        # 3
            {'params': [self.w1_v], 'lr': lr_w1_v_current},                          # 4
            {'params': [self.w1_conditioning], 'lr': lr_w1_conditioning_current},    # 5
            {'params': [self.b1], 'lr': lr_b1_current},                              # 6
            {'params': [self.w2], 'lr': lr_w2_current},                              # 7
            {'params': [self.b2], 'lr': lr_b2_current},                              # 8
            {'params': [self.w3], 'lr': lr_w3_current},                              # 9
            {'params': [self.b3], 'lr': lr_b3_current},                              # 10
            {'params': [self.conditioning_variable], 'lr': lr_conditioning_current}, # 11
            {'params': [self.features], 'lr': lr_features_current},                  # 12
            {'params': [self.m], 'lr': lr_m_current},                                # 13
            {'params': [self.s], 'lr': lr_s_current},                                # 14
            {'params': [self.q], 'lr': lr_q_current},                                # 15
        ]
        self.optimizer = torch.optim.Adam(param_group)
    # ### ### ### ### ###

    """def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1"""
    
    # ### ### ### ### ###
    
    # added
    def load_checkpoint(self, lp, path):
        checkpoint = torch.load(path, weights_only=False)
        # ##########################################################################################

        self.RGB = checkpoint[0]
        self.A = checkpoint[1]
        self.k = checkpoint[2]
        self.w1_uv = checkpoint[3]
        self.w1_v = checkpoint[4]
        self.w1_conditioning = checkpoint[5]
        self.b1 = checkpoint[6]
        self.w2 = checkpoint[7]
        self.b2 = checkpoint[8]
        self.w3 = checkpoint[9]
        self.b3 = checkpoint[10]
        self.conditioning_variable = checkpoint[11]
        self.descriptor_dim = int(self.conditioning_variable.shape[1])
        if self.descriptor_dim not in SUPPORTED_DESCRIPTOR_DIMS:
            raise ValueError(
                f"Unsupported checkpoint descriptor dimension: {self.descriptor_dim}"
            )
        if tuple(self.w1_conditioning.shape) != (64, self.descriptor_dim):
            raise ValueError(
                "Checkpoint descriptor tensors disagree: expected "
                f"w1_conditioning shape (64, {self.descriptor_dim}), got "
                f"{tuple(self.w1_conditioning.shape)}"
            )
        self.features = checkpoint[12]
        self.m = checkpoint[13]
        self.s = checkpoint[14]
        self.q = checkpoint[15]
        # ##########################################################################################
        
        self.iteration = int(checkpoint[16]['state'][0]['step'])
        self.training_setup(lp)
        # ##########################################################################################
        
        self.optimizer.load_state_dict(checkpoint[16])
        self.training_time = checkpoint[17]
        self.densification_birth_iteration = (
            checkpoint[18] if len(checkpoint) > 18 else None
        )
