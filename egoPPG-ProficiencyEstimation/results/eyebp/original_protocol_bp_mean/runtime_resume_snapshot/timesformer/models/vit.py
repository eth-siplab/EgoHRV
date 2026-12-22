# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Copyright 2020 Ross Wightman
# Modified Model definition

import torch
import torch.nn as nn
from functools import partial
import math
import warnings
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_block
import numpy as np

from timesformer.models.vit_utils import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timesformer.models.helpers import load_pretrained
from timesformer.models.vit_utils import DropPath, to_2tuple, trunc_normal_

from .build import MODEL_REGISTRY
from torch import einsum
from einops import rearrange, reduce, repeat

def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'patch_embed.proj', 'classifier': 'head',
        **kwargs
    }


default_cfgs = {
    'vit_base_patch16_224': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth',
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
    ),
}

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., with_qkv=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.with_qkv = with_qkv
        if self.with_qkv:
           self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
           self.proj = nn.Linear(dim, dim)
           self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x):
        B, N, C = x.shape
        if self.with_qkv:
           qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
           q, k, v = qkv[0], qkv[1], qkv[2]
        else:
           qkv = x.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
           q, k, v  = qkv, qkv, qkv

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        if self.with_qkv:
           x = self.proj(x)
           x = self.proj_drop(x)
        return x

class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0.1, act_layer=nn.GELU, norm_layer=nn.LayerNorm, attention_type='divided_space_time'):
        super().__init__()
        self.attention_type = attention_type
        assert(attention_type in ['divided_space_time', 'space_only','joint_space_time'])

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
           dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        ## Temporal Attention Parameters
        if self.attention_type == 'divided_space_time':
            self.temporal_norm1 = norm_layer(dim)
            self.temporal_attn = Attention(
              dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
            self.temporal_fc = nn.Linear(dim, dim)

        ## drop path
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)


    def forward(self, x, B, T, W):
        num_spatial_tokens = (x.size(1) - 1) // T
        H = num_spatial_tokens // W

        if self.attention_type in ['space_only', 'joint_space_time']:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x
        elif self.attention_type == 'divided_space_time':
            ## Temporal
            xt = x[:,1:,:]
            xt = rearrange(xt, 'b (h w t) m -> (b h w) t m',b=B,h=H,w=W,t=T)
            res_temporal = self.drop_path(self.temporal_attn(self.temporal_norm1(xt)))  # 784, 16, 768
            res_temporal = rearrange(res_temporal, '(b h w) t m -> b (h w t) m',b=B,h=H,w=W,t=T)
            res_temporal = self.temporal_fc(res_temporal)
            xt = x[:,1:,:] + res_temporal

            ## Spatial
            init_cls_token = x[:,0,:].unsqueeze(1)
            cls_token = init_cls_token.repeat(1, T, 1)
            cls_token = rearrange(cls_token, 'b t m -> (b t) m',b=B,t=T).unsqueeze(1)
            xs = xt
            xs = rearrange(xs, 'b (h w t) m -> (b t) (h w) m',b=B,h=H,w=W,t=T)
            xs = torch.cat((cls_token, xs), 1)
            res_spatial = self.drop_path(self.attn(self.norm1(xs)))

            ### Taking care of CLS token
            cls_token = res_spatial[:,0,:]
            cls_token = rearrange(cls_token, '(b t) m -> b t m',b=B,t=T)
            cls_token = torch.mean(cls_token,1,True) ## averaging for every frame
            res_spatial = res_spatial[:,1:,:]
            res_spatial = rearrange(res_spatial, '(b t) (h w) m -> b (h w t) m',b=B,h=H,w=W,t=T)
            res = res_spatial
            x = xt

            ## Mlp
            x = torch.cat((init_cls_token, x), 1) + torch.cat((cls_token, res), 1)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x

class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, T, H, W = x.shape
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.proj(x)
        W = x.size(-1)
        x = x.flatten(2).transpose(1, 2)
        return x, T, W


from collections import OrderedDict
def sequential(*args):
    """Advanced nn.Sequential.

    Args:
        nn.Sequential, nn.Module

    Returns:
        nn.Sequential
    """
    if len(args) == 1:
        if isinstance(args[0], OrderedDict):
            raise NotImplementedError('sequential does not support OrderedDict input.')
        return args[0]  # No sequential is needed.
    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            for submodule in module.children():
                modules.append(submodule)
        elif isinstance(module, nn.Module):
            modules.append(module)
    return nn.Sequential(*modules)


class PhysFusion(nn.Module):
    def __init__(self, phys_dims, fusion_hidden_dim=32, fusion_output_dim=50, dropout=0.1):
        """
        Args:
            phys_dims (dict): Dictionary mapping modality names (e.g., 'hr', 'hrv', 'rr') to their feature dimensions.
            fusion_hidden_dim (int): Dimension to project each modality.
            fusion_output_dim (int): Final output dimension after fusion.
            dropout (float): Dropout rate in the MLP.
        """
        super(PhysFusion, self).__init__()
        self.modalities = list(phys_dims.keys())

        # Create a LayerNorm for each modality to do normalization checks.
        self.norms = nn.ModuleDict({
            mod: nn.LayerNorm(phys_dims[mod]) for mod in self.modalities
        })
        # Linear layers to project each modality to a common hidden space.
        self.linears = nn.ModuleDict({
            mod: nn.Linear(phys_dims[mod], fusion_hidden_dim) for mod in self.modalities
        })
        # Learnable gating parameters to weight each modality.
        self.gate = nn.Parameter(torch.ones(len(self.modalities)))

        # MLP for feature interaction (nonlinear fusion).
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_hidden_dim * len(self.modalities), fusion_hidden_dim * len(self.modalities) // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim * len(self.modalities) // 2, fusion_output_dim)
        )

    def forward(self, phys_inputs):
        """
        Args:
            phys_inputs (dict): Dictionary mapping modality names to tensors of shape [B, feature_dim].
        Returns:
            Tensor of shape [B, fusion_output_dim] with the fused physiologic features.
        """
        modality_feats = []
        # Compute gating weights via a softmax over the learnable parameters.
        gate_weights = torch.softmax(self.gate, dim=0)

        for i, mod in enumerate(self.modalities):
            if mod in phys_inputs:
                # Normalize the modality features.
                x = self.norms[mod](phys_inputs[mod])
                # Project to the common fusion hidden dimension.
                x_proj = self.linears[mod](x)
                # Weight the modality's feature by its gating weight.
                modality_feats.append(gate_weights[i] * x_proj)

        if modality_feats:
            # Concatenate all modality features along the feature dimension.
            fused = torch.cat(modality_feats, dim=1)
            # Apply the interaction MLP.
            out = self.fusion_mlp(fused)
            return out
        else:
            return None


# ---------------------------
# 2. Attention-based Fusion Module
# ---------------------------
class PhysAttentionFusion(nn.Module):
    def __init__(self, phys_dims, hidden_dim=32, fusion_output_dim=50, num_heads=2, dropout=0.1):
        """
        Args:
            phys_dims (dict): Dictionary mapping modality names to their feature dimensions.
            hidden_dim (int): Dimension to project each modality.
            fusion_output_dim (int): Output dimension after fusion.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout rate.
        """
        super(PhysAttentionFusion, self).__init__()
        self.modalities = list(phys_dims.keys())

        # Create normalization and projection layers per modality.
        self.norms = nn.ModuleDict({
            mod: nn.LayerNorm(phys_dims[mod]) for mod in self.modalities
        })
        self.linears = nn.ModuleDict({
            mod: nn.Linear(phys_dims[mod], hidden_dim) for mod in self.modalities
        })

        # Multi-head self-attention over the modalities (each modality is treated as a token).
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads,
                                               dropout=dropout, batch_first=True)
        # MLP to combine the attended features.
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * len(self.modalities), fusion_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, phys_inputs):
        """
        Args:
            phys_inputs (dict): Dictionary mapping modality names to tensors of shape [B, feature_dim].
        Returns:
            Tensor of shape [B, fusion_output_dim] with the fused physiologic features.
        """
        modality_feats = []
        for mod in self.modalities:
            if mod in phys_inputs:
                x = self.norms[mod](phys_inputs[mod])
                x_proj = self.linears[mod](x)
                # Add a dimension so that each modality becomes a token in a sequence.
                modality_feats.append(x_proj.unsqueeze(1))  # shape: [B, 1, hidden_dim]

        if modality_feats:
            # Stack modalities to form a sequence: shape [B, num_modalities, hidden_dim]
            x_stack = torch.cat(modality_feats, dim=1)
            # Apply self-attention (using the same tensor for query, key, and value).
            attn_output, _ = self.attention(x_stack, x_stack, x_stack)
            # Flatten the output tokens.
            fused = attn_output.view(attn_output.size(0), -1)
            out = self.fusion_mlp(fused)
            return out
        else:
            return None


class VisionTransformer(nn.Module):
    """ Vision Transformer
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0.1, hybrid_backbone=None, norm_layer=nn.LayerNorm, num_frames=8, attention_type='divided_space_time', dropout=0., use_phys=False, phys_signals=None, use_hrv=False, use_bp=False, bp_feature_dim=6, activation_checkpoint=False, use_bp_hrv=False):
        super().__init__()
        self.attention_type = attention_type
        self.depth = depth
        self.dropout = nn.Dropout(dropout)
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.use_phys = use_phys
        self.phys_signals = phys_signals

        self.use_hrv = use_hrv
        self.use_bp = use_bp
        self.use_bp_hrv = use_bp_hrv
        self.activation_checkpoint = activation_checkpoint
        if use_bp_hrv and (not use_bp or not use_hrv or use_phys):
            raise ValueError("Joint fusion requires BP and HRV, without legacy USE_PHYS")
        if use_bp and (use_hrv or use_phys) and not use_bp_hrv:
            raise ValueError("BP fusion cannot be combined with legacy HR/HRV branches")

        ## Positional Embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches+1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        if self.attention_type != 'space_only':
            self.time_embed = nn.Parameter(torch.zeros(1, num_frames, embed_dim))
            self.time_drop = nn.Dropout(p=drop_rate)

        ## Attention Blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, attention_type=self.attention_type)
            for i in range(self.depth)])
        self.norm = norm_layer(embed_dim)

        # Classifier head
        if self.use_bp and not self.use_bp_hrv:
            self.bp_proj = nn.Sequential(
                norm_layer(bp_feature_dim), nn.Linear(bp_feature_dim, 50))
            self.head = nn.Linear(embed_dim + 50, num_classes) if num_classes > 0 else nn.Identity()
        elif self.use_phys:
            ll_size = 50
            in_ll = 0
            if 'hr' in self.phys_signals:
                self.hr_ll = nn.Linear(5, ll_size)
                self.norm_hr = norm_layer(5)
                # self.norm_hr = nn.GroupNorm(num_groups=1, num_channels=5)
                # self.scaler_hr = nn.Parameter(torch.ones(1, 5))
                in_ll += 5
            if 'hrv' in self.phys_signals:
                # self.hrv_ll = nn.Linear(5, ll_size)
                # self.norm_hrv = norm_layer(5)
                # self.norm_hrv = nn.GroupNorm(num_groups=1, num_channels=5)
                self.scaler_hrv = nn.Parameter(torch.ones(1, 5))
                in_ll += 5
            if 'rr' in self.phys_signals:
                # self.rr_ll = nn.Linear(5, ll_size)
                # self.norm_rr = norm_layer(5)
                # self.norm_rr = nn.GroupNorm(num_groups=1, num_channels=5)
                self.scaler_rr = nn.Parameter(torch.ones(1, 5))
                in_ll += 5
            # self.phys_ll = nn.Linear(len(self.phys_signals) * 5, ll_size)  # good
            # self.phys_ll = nn.Linear(in_ll, ll_size)  # good
            # self.phys_ll = nn.Linear(in_ll, ll_size)
            # self.norm_phys = nn.GroupNorm(num_groups=3, num_channels=15)  # GOOD! 5/15
            # self.residual_proj = nn.Linear(in_ll, ll_size)

            # self.phys_ll = nn.Linear(len(self.phys_signals) * ll_size, len(self.phys_signals) * ll_size)  # good
            # self.head = nn.Linear(embed_dim + nt, num_classes) if num_classes > 0 else nn.Identity()
            self.head = nn.Linear(embed_dim + ll_size, num_classes) if num_classes > 0 else nn.Identity()
            # self.head = nn.Linear(embed_dim + ll_size, num_classes) if num_classes > 0 else nn.Identity()  # good

            """phys_dims = {}
            if 'hr' in self.phys_signals:
                phys_dims['hr'] = 5
            if 'hrv' in self.phys_signals:
                phys_dims['hrv'] = 5
            if 'rr' in self.phys_signals:
                phys_dims['rr'] = 5

            # Choose one fusion method:
            # self.phys_fusion = PhysFusion(phys_dims, fusion_hidden_dim=32, fusion_output_dim=50)
            self.phys_fusion = PhysAttentionFusion(phys_dims, hidden_dim=32, fusion_output_dim=50)
            self.head = nn.Linear(embed_dim + 50, num_classes) if num_classes > 0 else nn.Identity()"""
        elif self.use_hrv:
            self.phys_d = 128  # hidden size for phys stream
            # project per-timestep [hr, logvar] -> phys_d
            self.phys_proj = nn.Linear(2, self.phys_d)

            self.use_logvar = False
            # init_gate = 1.0 if self.use_logvar else 0.0
            # if True: # learnable gate
            #     self.logvar_gate = nn.Parameter(torch.tensor(init_gate, dtype=torch.float32))
            # else:
            #     self.register_buffer("logvar_gate", torch.tensor(init_gate, dtype=torch.float32))

            # lightweight temporal encoder over the sequence
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.phys_d, nhead=4, dim_feedforward=256,
                dropout=0.1, batch_first=True
            )
            self.phys_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
            # single-vector attention pooling over time (learned)
            self.phys_attn_vec = nn.Linear(self.phys_d, 1)

            # new head uses CLS(viT) + pooled phys
            self.head = nn.Linear(embed_dim + self.phys_d, num_classes) if num_classes > 0 else nn.Identity()
            if self.use_bp_hrv:
                self.bp_proj = nn.Sequential(norm_layer(bp_feature_dim), nn.Linear(bp_feature_dim, 50))
                self.head = nn.Linear(embed_dim + self.phys_d + 50, num_classes) if num_classes > 0 else nn.Identity()
        else:
            self.head2 = nn.Linear(embed_dim, 856)
            self.head = nn.Linear(856, num_classes) if num_classes > 0 else nn.Identity()
            # self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

        ## initialization of temporal attention weights
        if self.attention_type == 'divided_space_time':
            i = 0
            for m in self.blocks.modules():
                m_str = str(m)
                if 'Block' in m_str:
                    if i > 0:
                      nn.init.constant_(m.temporal_fc.weight, 0)
                      nn.init.constant_(m.temporal_fc.bias, 0)
                    i += 1

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _build_phys_mask(self, x, lengths=None):
        # x: [B, T] (hr or logvar), may contain NaNs if padded
        if lengths is not None:
            B, T = x.shape
            arange = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            # Transformer expects True for PAD positions
            pad_mask = ~(arange < lengths.unsqueeze(1))
        else:
            pad_mask = ~torch.isfinite(x)
        return pad_mask  # [B, T] bool

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'time_embed'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):  # x: 1, 3, 16, 448, 448
        B = x.shape[0]
        x, T, W = self.patch_embed(x)  # patch_size=16, embed_dim=768, x: [16, 784, 768], T: 16, W:28
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)  # [16, 1, 768]
        x = torch.cat((cls_tokens, x), dim=1)  # [16, 785, 768]

        ## resizing the positional embeddings in case they don't match the input at inference
        if x.size(1) != self.pos_embed.size(1):
            pos_embed = self.pos_embed
            cls_pos_embed = pos_embed[0,0,:].unsqueeze(0).unsqueeze(1)
            other_pos_embed = pos_embed[0,1:,:].unsqueeze(0).transpose(1, 2)
            P = int(other_pos_embed.size(2) ** 0.5)
            H = x.size(1) // W
            other_pos_embed = other_pos_embed.reshape(1, x.size(2), P, P)
            new_pos_embed = F.interpolate(other_pos_embed, size=(H, W), mode='nearest')
            new_pos_embed = new_pos_embed.flatten(2)
            new_pos_embed = new_pos_embed.transpose(1, 2)
            new_pos_embed = torch.cat((cls_pos_embed, new_pos_embed), 1)
            x = x + new_pos_embed
        else:
            x = x + self.pos_embed
        x = self.pos_drop(x)


        ## Time Embeddings
        if self.attention_type != 'space_only':
            cls_tokens = x[:B, 0, :].unsqueeze(1)  # [1, 1, 768]
            x = x[:, 1:]
            x = rearrange(x, '(b t) n m -> (b n) t m',b=B,t=T)
            ## Resizing time embeddings in case they don't match
            if T != self.time_embed.size(1):
                time_embed = self.time_embed.transpose(1, 2)
                new_time_embed = F.interpolate(time_embed, size=(T), mode='nearest')
                new_time_embed = new_time_embed.transpose(1, 2)
                x = x + new_time_embed
            else:
                x = x + self.time_embed
            x = self.time_drop(x)
            x = rearrange(x, '(b n) t m -> b (n t) m',b=B,t=T)  # [1, 12544, 768]
            x = torch.cat((cls_tokens, x), dim=1)

        ## Attention blocks
        for blk in self.blocks:
            if self.activation_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint_block(blk, x, B, T, W, use_reentrant=False, preserve_rng_state=True)
            else:
                x = blk(x, B, T, W)

        ### Predictions for space-only baseline
        if self.attention_type == 'space_only':
            x = rearrange(x, '(b t) n m -> b t n m',b=B,t=T)
            x = torch.mean(x, 1) # averaging predictions for every frame

        x = self.norm(x)
        return x[:, 0]

    def forward(self, x_in):
        x1 = self.forward_features(x_in[0])
        if self.use_bp and not self.use_bp_hrv:
            return self.head(torch.cat((x1, self.bp_proj(x_in[1])), dim=1))
        # import pdb; pdb.set_trace()
        if self.use_hrv:
            offset = 2 if self.use_bp_hrv else 1
            hr, logv = x_in[offset], x_in[offset + 1]
            lengths = x_in[offset + 2] if len(x_in) > offset + 2 else None

            # build mask (True = PAD)
            pad_mask = self._build_phys_mask(hr, lengths)  # [B, T]

            # g = self.logvar_gate
            # logv = g * logv if self.use_logvar else torch.zeros_like(logv)

            # stack per-timestep features: [B, T, 2]
            phys_seq = torch.stack([hr, logv], dim=-1)
            phys_seq = torch.nan_to_num(phys_seq, nan=0.0)

            # project and encode: [B, T, phys_d]
            phys_h = self.phys_proj(phys_seq)
            phys_h = self.phys_enc(phys_h, src_key_padding_mask=pad_mask)

            # attention pooling over time (uses all steps, mask-safe)
            scores = self.phys_attn_vec(phys_h).squeeze(-1)          # [B, T]
            scores.masked_fill_(pad_mask, float('-inf'))
            attn = scores.softmax(dim=1)                              # [B, T]
            phys_vec = (attn.unsqueeze(-1) * phys_h).sum(dim=1)       # [B, phys_d]

            # fuse with ViT CLS
            x_cls = torch.cat([x1, self.bp_proj(x_in[1]), phys_vec], dim=1) if self.use_bp_hrv else torch.cat([x1, phys_vec], dim=1)
            x = self.head(x_cls)
            return x
        if self.use_phys:
            x_phys = []
            if 'hr' in self.phys_signals:
                x_hr = self.norm_hr(x_in[1])
                # x_hr = x_in[1]
                x_hr = self.hr_ll(x_hr)
                # x1 = torch.cat((x1, x_hr), 1)
                # x_phys.append(x_hr)
                # x_phys.append(x_in[1])  # GOOD
                # x_hr = x_in[1] * self.scaler_hr
                x_phys.append(x_hr)
            if 'hrv' in self.phys_signals:
                # x_hrv = self.norm_hrv(x_in[2])
                # x_hrv = self.hrv_ll(x_hrv)
                # x1 = torch.cat((x1, x_hrv), 1)
                # x_phys.append(x_hrv)
                # x_phys.append(x_in[2])  # GOOD
                x_hrv = x_in[2] * self.scaler_hrv
                x_phys.append(x_hrv)
            if 'rr' in self.phys_signals:
                # x_rr = self.norm_rr(x_in[3])
                # x_rr = self.rr_ll(x_rr)
                # x1 = torch.cat((x1, x_rr), 1)
                # x_phys.append(x_rr)
                # x_phys.append(x_in[3])  # GOOD
                x_rr = x_in[3] * self.scaler_rr
                x_phys.append(x_rr)

            if x_phys:  # Only concatenate if there are elements
                x_phys = torch.cat(x_phys, dim=1)
                # x_phys = self.norm_phys(x_phys)
                # phys_transformed = self.phys_ll(x_phys)
                # Compute the residual branch.
                # phys_residual = self.residual_proj(x_phys)
                # Combine the two branches (simple addition).
                # phys_fused = phys_transformed + phys_residual
                # Concatenate with vision features.
                # x1 = torch.cat((x1, phys_transformed), dim=1)
                # x_phys = self.norm_phys(x_phys)  # ToDo
                # x_phys = self.phys_ll(x_phys)
                # x1 = torch.cat((x1, x_phys), dim=1)
            # x_phys = torch.cat((x_hr, x_hrv, x_rr), 1)
            # x_phys = torch.cat(x_phys, 1)
            # x_phys = self.phys_ll(x_phys)
            # x1 = torch.cat((x1, x_phys), 1)
            # x = self.head(x1)
            # x = self.head(torch.cat((x1, x_in[1].expand(1, 1)), 1))

            """phys_inputs = {}
            # Populate the dictionary with the physiologic inputs as appropriate.
            if 'hr' in self.phys_signals:
                phys_inputs['hr'] = x_in[1]
            if 'hrv' in self.phys_signals:
                phys_inputs['hrv'] = x_in[2]
            if 'rr' in self.phys_signals:
                phys_inputs['rr'] = x_in[3]

            # Fuse the physiologic features using the chosen fusion module.
            x_phys = self.phys_fusion(phys_inputs)"""
            if x_phys is not None:
                # Concatenate the vision features with the fused physiologic features.
                x_phys = x_phys * 0
                x1 = torch.cat((x1, x_phys), dim=1)
            x = self.head(x1)
        else:
            x = self.head2(x1)
            x = self.head(x)
            # x = self.head(x1)
        return x


def _conv_filter(state_dict, patch_size=16):
    """ convert patch embedding weight from manual patchify + linear proj to conv"""
    out_dict = {}
    for k, v in state_dict.items():
        if 'patch_embed.proj.weight' in k:
            if v.shape[-1] != patch_size:
                patch_size = v.shape[-1]
            v = v.reshape((v.shape[0], 3, patch_size, patch_size))
        out_dict[k] = v
    return out_dict


@MODEL_REGISTRY.register()
class vit_base_patch16_224(nn.Module):
    def __init__(self, cfg, **kwargs):
        super(vit_base_patch16_224, self).__init__()
        self.pretrained = True  # always true to load pretrained vision transformer
        patch_size = 16
        self.model = VisionTransformer(img_size=cfg.DATA.TRAIN_CROP_SIZE, num_classes=cfg.MODEL.NUM_CLASSES, patch_size=patch_size, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                                        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                                        num_frames=cfg.DATA.NUM_FRAMES, attention_type=cfg.TIMESFORMER.ATTENTION_TYPE,
                                        use_phys=cfg.DATA.USE_PHYS, phys_signals=cfg.DATA.PHYS_SIGNALS,
                                        use_hrv=cfg.DATA.USE_HRV, use_bp=cfg.DATA.USE_BP,
                                        bp_feature_dim=cfg.DATA.BP_FEATURE_DIM,
                                        activation_checkpoint=cfg.MODEL.ACTIVATION_CHECKPOINT,
                                        use_bp_hrv=getattr(cfg.DATA, "USE_BP_HRV", False), **kwargs) # embed was 768

        self.attention_type = cfg.TIMESFORMER.ATTENTION_TYPE
        self.model.default_cfg = default_cfgs['vit_base_patch16_224']
        self.num_patches = (cfg.DATA.TRAIN_CROP_SIZE // patch_size) * (cfg.DATA.TRAIN_CROP_SIZE // patch_size)
        pretrained_model = cfg.TIMESFORMER.PRETRAINED_MODEL
        if self.pretrained:
            load_pretrained(self.model, num_classes=self.model.num_classes, in_chans=kwargs.get('in_chans', 3), filter_fn=_conv_filter, img_size=cfg.DATA.TRAIN_CROP_SIZE, num_frames=cfg.DATA.NUM_FRAMES, num_patches=self.num_patches, attention_type=self.attention_type, pretrained_model=pretrained_model)

    def forward(self, x):
        x = self.model(x)
        return x


@MODEL_REGISTRY.register()
class TimeSformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, num_classes=400, num_frames=8, attention_type='divided_space_time', pretrained_model='', **kwargs):
        super(TimeSformer, self).__init__()
        self.pretrained = True
        self.model = VisionTransformer(img_size=img_size, num_classes=num_classes, patch_size=patch_size, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, num_frames=num_frames, attention_type=attention_type, **kwargs)

        self.attention_type = attention_type
        self.model.default_cfg = default_cfgs['vit_base_patch'+str(patch_size)+'_224']
        self.num_patches = (img_size // patch_size) * (img_size // patch_size)
        if self.pretrained:
            load_pretrained(self.model, num_classes=self.model.num_classes, in_chans=kwargs.get('in_chans', 3), filter_fn=_conv_filter, img_size=img_size, num_frames=num_frames, num_patches=self.num_patches, attention_type=self.attention_type, pretrained_model=pretrained_model)

    def forward(self, x):
        x = self.model(x)
        return x
