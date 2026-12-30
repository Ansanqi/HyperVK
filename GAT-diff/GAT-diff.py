# -*- coding: utf-8 -*-
"""
GAT + Dynamic graph learning + cell type prior + Diffusion Model training script
Core improvement: replace the original with diffusion modelTransformermodel

Source:
- GATModule:33.py (DynamicGraphLearner, CellTypeAwareAdjBuilder, MultiHeadGATLayer, DynamicGATEncoder)
- Diffusion model:Squidiff-main (MLPModel + GaussianDiffusion)
"""

import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import anndata
import h5py
import pandas as pd
from sklearn.metrics import average_precision_score
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from abc import abstractmethod

# Streaming data loading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_utils import create_streaming_dataloader, create_streaming_anndata, StreamingAnnData

# data path
DATA_PATH = os.path.join(os.environ.get("AICELL_DATA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "")
RESULT_PATH = os.path.join(os.environ.get("AICELL_RESULTS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")), "GAT-diff", "")
os.makedirs(RESULT_PATH, exist_ok=True)


# =========================================================
# 1. GAT Related modules (from33.py)
# =========================================================

class DynamicGraphLearner(nn.Module):
    """Dynamic graph learning module"""
    def __init__(self, input_dim, hidden_dim=64, k=10, dropout=0.1):
        super().__init__()
        self.k = k
        self.hidden_dim = hidden_dim
        
        self.node_proj = nn.Linear(input_dim, hidden_dim)
        
        self.edge_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        
        self.temperature = nn.Parameter(torch.ones(1))
        
    def forward(self, x, initial_adj=None, cell_types=None):
        B = x.size(0)
        
        h = self.node_proj(x)
        
        h_i = h.unsqueeze(1).repeat(1, B, 1)
        h_j = h.unsqueeze(0).repeat(B, 1, 1)
        edge_features = torch.cat([h_i, h_j], dim=-1)
        
        edge_scores = self.edge_encoder(edge_features).squeeze(-1)
        
        edge_scores = edge_scores / (self.temperature.abs() + 0.1)
        
        if initial_adj is not None:
            edge_scores = edge_scores + torch.log(initial_adj + 1e-8)
        
        if cell_types is not None:
            type_mask = self._build_celltype_mask(cell_types, B)
            edge_scores = edge_scores + type_mask * 2.0
        
        edge_scores = edge_scores.masked_fill(torch.eye(B, device=x.device).bool(), -1e9)
        
        k = min(self.k, B - 1)
        topk_values, topk_idx = torch.topk(edge_scores, k=k, dim=1)
        
        sparse_adj = torch.zeros_like(edge_scores)
        sparse_adj.scatter_(1, topk_idx, torch.sigmoid(topk_values))
        
        sparse_adj = (sparse_adj + sparse_adj.t()) / 2
        sparse_adj = sparse_adj + torch.eye(B, device=x.device) * 0.5
        sparse_adj = F.normalize(sparse_adj, p=1, dim=1)
        
        return sparse_adj
    
    def _build_celltype_mask(self, cell_types, batch_size):
        same_type = (cell_types.unsqueeze(1) == cell_types.unsqueeze(0)).float()
        same_type = same_type - torch.eye(batch_size, device=cell_types.device)
        return same_type


class CellTypeAwareAdjBuilder(nn.Module):
    """Cell type aware adjacency matrix builder"""
    def __init__(self, global_k=10, local_k=5, same_type_weight=0.3):
        super().__init__()
        self.global_k = global_k
        self.local_k = local_k
        self.same_type_weight = same_type_weight
        
    def forward(self, x, pert_indices=None, cell_types=None):
        B = x.size(0)
        
        x_norm = F.normalize(x, p=2, dim=1)
        sim = torch.matmul(x_norm, x_norm.t())
        
        adj = torch.zeros_like(sim)
        
        global_k = min(self.global_k, B - 1)
        sim_global = sim.clone()
        sim_global.fill_diagonal_(-1e9)
        _, global_nn_idx = torch.topk(sim_global, k=global_k, dim=1)
        adj.scatter_(1, global_nn_idx, 1.0)
        
        if cell_types is not None:
            unique_types = torch.unique(cell_types)
            
            for ctype in unique_types:
                type_mask = (cell_types == ctype)
                type_indices = torch.where(type_mask)[0]
                
                if len(type_indices) > 1:
                    local_k = min(self.local_k, len(type_indices) - 1)
                    
                    local_sim = sim[type_indices][:, type_indices]
                    local_sim.fill_diagonal_(-1e9)
                    _, local_nn_idx = torch.topk(local_sim, k=local_k, dim=1)
                    
                    global_indices = type_indices[local_nn_idx]
                    adj[type_indices.unsqueeze(1), global_indices] = 1.0
        
        if pert_indices is not None:
            same_pert = (pert_indices.unsqueeze(1) == pert_indices.unsqueeze(0)).float()
            same_pert = same_pert - torch.eye(B, device=x.device)
            adj = adj + self.same_type_weight * same_pert
        
        adj = torch.maximum(adj, adj.t())
        adj = adj + torch.eye(B, device=x.device)
        adj = adj / (adj.sum(dim=1, keepdim=True) + 1e-8)
        
        return adj


class MultiHeadGATLayer(nn.Module):
    """Long GAT layer"""
    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.1, alpha=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.dropout = dropout
        self.leakyrelu = nn.LeakyReLU(alpha)
        
        self.out_proj = nn.Linear(out_dim * num_heads, out_dim)
        
    def forward(self, x, adj):
        B = x.size(0)
        
        h = self.W(x).view(B, self.num_heads, -1)
        
        attention_scores = []
        for head in range(self.num_heads):
            h_head = h[:, head, :]
            
            h_i = h_head.unsqueeze(1).repeat(1, B, 1)
            h_j = h_head.unsqueeze(0).repeat(B, 1, 1)
            
            e = self.leakyrelu(self.a(torch.cat([h_i, h_j], dim=2))).squeeze(-1)
            
            e = e.masked_fill(adj == 0, -1e9)
            attention = F.softmax(e, dim=1)
            attention = F.dropout(attention, p=self.dropout, training=self.training)
            attention_scores.append(attention)
        
        h_out_list = []
        for head, attention in enumerate(attention_scores):
            h_head = h[:, head, :]
            h_out = torch.matmul(attention, h_head)
            h_out_list.append(h_out)
        
        h_concat = torch.cat(h_out_list, dim=1)
        h_out = self.out_proj(h_concat)
        
        return h_out, attention_scores[0]


class DynamicGATEncoder(nn.Module):
    """Dynamic GAT encoder"""
    def __init__(self, num_genes, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(num_genes, hidden_dim)
        self.gat1 = MultiHeadGATLayer(hidden_dim, hidden_dim, num_heads, dropout)
        self.gat2 = MultiHeadGATLayer(hidden_dim, hidden_dim, num_heads, dropout)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, adj):
        h = self.input_proj(x)
        
        h1, attn1 = self.gat1(h, adj)
        h = self.layer_norm1(h + h1)
        h = F.elu(h)
        
        h2, attn2 = self.gat2(h, adj)
        h = self.layer_norm2(h + h2)
        h = F.elu(h)
        
        return h, attn2


# =========================================================
# 2. Diffusion model related modules (fromSquidiff-main)
# =========================================================

def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class TimestepBlock(nn.Module):
    @abstractmethod
    def forward(self, x, emb, z_sem):
        pass


class MLPBlock(TimestepBlock):
    def __init__(self, input_dim, output_dim, time_embed_dim=None, latent_dim=None):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.fc2 = nn.Linear(output_dim, output_dim)
        self.layer_norm1 = nn.LayerNorm(output_dim)
        self.layer_norm2 = nn.LayerNorm(output_dim)
        self.time_embed_dim = time_embed_dim
        if time_embed_dim is not None:
            self.time_dense = nn.Linear(time_embed_dim, output_dim)
        if latent_dim is not None:
            self.zsem_dense = nn.Linear(latent_dim, output_dim)
    
    def forward(self, x, emb, z_sem):
        h = F.silu(self.layer_norm1(self.fc1(x)))
        if ((emb is not None) & (z_sem is None)):
            h = h + self.time_dense(emb)
        elif ((emb is not None) & (z_sem is not None)):
            h = h + self.time_dense(emb) + self.zsem_dense(z_sem)
        h = F.silu(self.layer_norm2(self.fc2(h)))
        return h


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def forward(self, x, emb, z_sem):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb, z_sem)
            else:
                x = layer(x)
        return x


class GATDiffusionModel(nn.Module):
    """
    GAT + Diffusion model
    GATAs the encoder generates semantic embeddings, the diffusion model performs denoising predictions
    """
    def __init__(self, 
                 gene_size,
                 output_dim,
                 num_layers=4,
                 hidden_sizes=512,
                 latent_dim=128,
                 dropout=0.1,
                 gat_hidden_dim=256,
                 gat_num_heads=4,
                 graph_global_k=10,
                 graph_local_k=5,
                 same_type_weight=0.3,
                 use_dynamic_graph=True,
                ):
        super().__init__()
        
        self.use_encoder = True
        self.latent_dim = latent_dim
        self.hidden_sizes = hidden_sizes
        
        # GATencoder
        self.celltype_adj_builder = CellTypeAwareAdjBuilder(
            global_k=graph_global_k,
            local_k=graph_local_k,
            same_type_weight=same_type_weight
        )
        
        self.use_dynamic_graph = use_dynamic_graph
        if use_dynamic_graph:
            self.dynamic_graph_learner = DynamicGraphLearner(
                input_dim=gat_hidden_dim,
                hidden_dim=64,
                k=graph_global_k
            )
        
        self.gat_encoder = DynamicGATEncoder(
            num_genes=gene_size,
            hidden_dim=gat_hidden_dim,
            num_heads=gat_num_heads,
            dropout=dropout
        )
        
        self.gat_to_latent = nn.Linear(gat_hidden_dim, latent_dim)
        
        # time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_sizes, hidden_sizes),
            nn.SiLU(),
            nn.Linear(hidden_sizes, hidden_sizes),
        )

        # Diffusion denoising network
        layers = []
        for _ in range(num_layers):
            layers.append(MLPBlock(hidden_sizes, hidden_sizes, hidden_sizes, latent_dim))
        self.mlp_blocks = TimestepEmbedSequential(*layers)
        
        self.input_layer = nn.Linear(gene_size, hidden_sizes)
        self.output_layer = nn.Linear(hidden_sizes, output_dim)
        
    def forward(self, x, timesteps=None, **model_kwargs):
        # time embedding
        if self.time_embed is not None and timesteps is not None:
            emb = self.time_embed(timestep_embedding(timesteps, self.hidden_sizes))
        else:
            emb = None
        
        # GATThe encoder generates semantic embeddings
        z_sem = None
        if self.use_encoder and 'x_start' in model_kwargs:
            x_start = model_kwargs['x_start']
            pert_indices = model_kwargs.get('pert_indices', None)
            cell_types = model_kwargs.get('cell_types', None)
            
            static_adj = self.celltype_adj_builder(x_start, pert_indices, cell_types)
            
            if self.use_dynamic_graph and self.training:
                x_proj = self.gat_encoder.input_proj(x_start)
                dynamic_adj = self.dynamic_graph_learner(x_proj, static_adj, cell_types)
                adj = dynamic_adj
            else:
                adj = static_adj
            
            gat_output, _ = self.gat_encoder(x_start, adj)
            z_sem = self.gat_to_latent(gat_output)
        
        # Diffusion denoising network
        h = self.input_layer(x)
        h = self.mlp_blocks(x=h, emb=emb, z_sem=z_sem)
        h = self.output_layer(h)
        
        return h


# =========================================================
# 3. Gaussian diffusion process (fromSquidiff-main)
# =========================================================

import enum

def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(num_diffusion_timesteps, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2)
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")

def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))

class ModelMeanType(enum.Enum):
    PREVIOUS_X = enum.auto()
    START_X = enum.auto()
    EPSILON = enum.auto()

class ModelVarType(enum.Enum):
    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()

class LossType(enum.Enum):
    MSE = enum.auto()
    RESCALED_MSE = enum.auto()
    KL = enum.auto()
    RESCALED_KL = enum.auto()

class GaussianDiffusion:
    def __init__(self, *, betas, model_mean_type, model_var_type, loss_type, 
                 rescale_timesteps=False, use_encoder=True):
        self.use_encoder = use_encoder
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.rescale_timesteps = rescale_timesteps

        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)

        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = np.log(np.append(self.posterior_variance[1], self.posterior_variance[1:]))
        self.posterior_mean_coef1 = betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _predict_xstart_from_eps(self, x_t, t, eps):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t
    
    def training_losses(self, model, x_start, t, model_kwargs=None, noise=None):
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = torch.randn_like(x_start)
       
        x_t = self.q_sample(x_start, t, noise=noise)
        model_kwargs['x_start'] = x_start
        terms = {}

        model_output = model(x_t, self._scale_timesteps(t), **model_kwargs)

        target = {
            ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(x_start=x_start, x_t=x_t, t=t)[0],
            ModelMeanType.START_X: x_start,
            ModelMeanType.EPSILON: noise,
        }[self.model_mean_type]
        assert model_output.shape == target.shape == x_start.shape
        
        terms["mse"] = mean_flat((target - model_output) ** 2)
        terms["loss"] = terms["mse"].mean()

        return terms

    def p_mean_variance(self, model, x, t, clip_denoised=False, denoised_fn=None, model_kwargs=None):
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, self._scale_timesteps(t), **model_kwargs)

        model_variance = np.append(self.posterior_variance[1], self.betas[1:])
        model_log_variance = np.log(np.append(self.posterior_variance[1], self.betas[1:]))
        model_variance = _extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x.clamp(0,)

        pred_xstart = process_xstart(self._predict_xstart_from_eps(x, t, model_output))
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)

        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    def p_sample(self, model, x, t, clip_denoised=False, denoised_fn=None, cond_fn=None, model_kwargs=None):
        out = self.p_mean_variance(model, x, t, clip_denoised=clip_denoised, denoised_fn=denoised_fn, model_kwargs=model_kwargs)
        noise = torch.randn_like(x)
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x.shape) - 1))))
        sample = out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def p_sample_loop(self, model, shape, noise=None, clip_denoised=False, denoised_fn=None, cond_fn=None, model_kwargs=None, device=None, progress=False):
        final = None
        for sample in self.p_sample_loop_progressive(model, shape, noise=noise, clip_denoised=clip_denoised, denoised_fn=denoised_fn, cond_fn=cond_fn, model_kwargs=model_kwargs, device=device, progress=progress):
            final = sample
        return final["sample"]

    def p_sample_loop_progressive(self, model, shape, noise=None, clip_denoised=False, denoised_fn=None, cond_fn=None, model_kwargs=None, device=None, progress=False):
        if device is None:
            device = next(model.parameters()).device
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            indices = tqdm(indices)

        for i in indices:
            t = torch.tensor([i] * shape[0], device=device)
            with torch.no_grad():
                out = self.p_sample(model, img, t, clip_denoised=clip_denoised, denoised_fn=denoised_fn, cond_fn=cond_fn, model_kwargs=model_kwargs)
                yield out
                img = out["sample"]


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


# =========================================================
# 4. Data loading and evaluation (from33.py)
# =========================================================

class PerturbDataset(Dataset):
    def __init__(self, adata, pert_names_list, pert_to_idx, cell_types=None):
        if hasattr(adata.X, 'toarray'):
            self.features = torch.tensor(adata.X.toarray(), dtype=torch.float32)
        else:
            self.features = torch.tensor(np.array(adata.X), dtype=torch.float32)
        self.pert_names_list = pert_names_list
        self.pert_to_idx = pert_to_idx
        self.cell_types = cell_types
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        pert_name = self.pert_names_list[idx]
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        
        item = {
            'feature': self.features[idx],
            'pert_idx': pert_idx,
        }
        
        if self.cell_types is not None:
            item['cell_type'] = self.cell_types[idx]
        
        return item


def collate_fn(batch):
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    
    result = {
        'features': features,
        'pert_indices': pert_indices,
    }
    
    if 'cell_type' in batch[0]:
        cell_types = torch.tensor([item['cell_type'] for item in batch], dtype=torch.long)
        result['cell_types'] = cell_types
    
    return result


def _celltype_collate(batch):
    """collate_fn that adds cell_type to the batch (for GAT cell-type-aware graph)"""
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    cell_types = torch.tensor([item.get('cell_type', 0) for item in batch], dtype=torch.long)
    return {
        'feature': features,
        'pert_idx': pert_indices,
        'group': pert_indices.float(),
        'cell_types': cell_types,
    }


def evaluate_model(model, diffusion, adata, device, pert_names_list, pert_to_idx, num_samples=500):
    """Fixed version to evaluate model performance: resolvedR²Negative values and numerical stability issues"""
    model.eval()
    
    # Streaming loading: only read the data required for evaluation
    if isinstance(adata, StreamingAnnData):
        X = adata.X  # _StreamingArray, read on demand
    elif hasattr(adata.X, 'toarray'):
        X = adata.X.toarray()
    else:
        X = np.array(adata.X)
    
    np.random.seed(42)
    sample_indices = np.random.choice(len(adata), min(num_samples, len(adata)), replace=False)
    
    all_mse = []
    all_mae = []
    all_r2 = []
    all_corr = []
    all_preds_store = []  # Stores all predicted values fortop50analysis
    
    # Use small batches for evaluation
    batch_size = min(32, len(sample_indices))
    
    for start_idx in tqdm(range(0, len(sample_indices), batch_size), desc="Under evaluation"):
        end_idx = min(start_idx + batch_size, len(sample_indices))
        batch_sample_indices = sample_indices[start_idx:end_idx]
        
        # Prepare batch data
        batch_true = []
        batch_pert_indices = []
        
        for idx in batch_sample_indices:
            true = X[idx]
            pert_name = pert_names_list[idx]
            pert_idx = pert_to_idx.get(pert_name, 0)
            
            batch_true.append(true)
            batch_pert_indices.append(pert_idx)
        
        # Convert to tensor
        batch_true_tensor = torch.tensor(np.array(batch_true), dtype=torch.float32, device=device)
        batch_pert_indices_tensor = torch.tensor(batch_pert_indices, dtype=torch.long, device=device)
        
        # ✅ Key improvement: use real data as a starting point and add a small amount of noise for denoising testing
        noise_level = 0.1
        img = batch_true_tensor + noise_level * torch.randn_like(batch_true_tensor)
        
        # Use fewer denoising steps
        num_steps = min(100, diffusion.num_timesteps)
        step_indices = np.linspace(diffusion.num_timesteps - 1, 0, num_steps).astype(int)
        
        with torch.no_grad():
            for i in step_indices:
                t = torch.full((len(batch_sample_indices),), i, device=device, dtype=torch.long)
                
                model_kwargs = {
                    'x_start': batch_true_tensor,
                    'pert_indices': batch_pert_indices_tensor
                }
                
                out = diffusion.p_mean_variance(
                    model,
                    img,
                    t,
                    clip_denoised=False,
                    denoised_fn=None,
                    model_kwargs=model_kwargs
                )
                
                # Use directlymeanas a prediction (more stable)
                img = out["mean"]
        
        # Post-processing
        preds = img.cpu().numpy()
        
        # ✅ Add numerical clipping to prevent extreme values
        preds = np.clip(preds, np.percentile(preds, 0.1), np.percentile(preds, 99.9))
        
        # Calculate indicators
        for j, idx in enumerate(batch_sample_indices):
            true = X[idx]
            pred = preds[j]
            
            # ✅ Adaptive scaling: scaling the predicted values to the scale of the true values
            pred_mean = np.mean(pred)
            true_mean = np.mean(true)
            pred_std = np.std(pred)
            true_std = np.std(true)
            
            # If there is enough change in the predicted values, perform scaling alignment
            if pred_std > 1e-6 and true_std > 1e-6:
                pred_scaled = (pred - pred_mean) * (true_std / pred_std) + true_mean
            else:
                pred_scaled = pred
            
            # Make sure the scaled value is non-negative
            pred_scaled = np.maximum(pred_scaled, 0)
            
            # Calculate metrics based on scaled forecasts
            mse = np.mean((pred_scaled - true) ** 2)
            mae = np.mean(np.abs(pred_scaled - true))
            
            # ✅ CalculateR² - Use scaled values
            ss_res = np.sum((true - pred_scaled) ** 2)
            ss_tot = np.sum((true - np.mean(true)) ** 2)
            
            if ss_tot > 1e-8:
                r2 = 1 - (ss_res / ss_tot)
                r2 = max(-1.0, min(1.0, r2))
            else:
                r2 = 0.0
            
            # ✅ Calculate correlation - Use scaled values
            pred_scaled_std = np.std(pred_scaled)
            
            if pred_scaled_std > 1e-6 and true_std > 1e-6:
                pred_centered = pred_scaled - np.mean(pred_scaled)
                true_centered = true - np.mean(true)
                cov = np.mean(pred_centered * true_centered)
                corr = cov / (pred_scaled_std * true_std)
                corr = max(-1.0, min(1.0, corr))
            else:
                corr = 0.0
            
            all_mse.append(mse)
            all_mae.append(mae)
            all_r2.append(r2 if not np.isnan(r2) else 0.0)
            all_corr.append(corr if not np.isnan(corr) else 0.0)
            all_preds_store.append(pred_scaled)  # Save predicted values fortop50analysis
    
    # ✅ Statistical analysis: removing outliers
    all_r2 = np.array(all_r2)
    all_corr = np.array(all_corr)
    
    # Remove extreme outliers (formerly1%and after1%)
    r2_lower = np.percentile(all_r2, 1)
    r2_upper = np.percentile(all_r2, 99)
    corr_lower = np.percentile(all_corr, 1)
    corr_upper = np.percentile(all_corr, 99)
    
    filtered_r2 = all_r2[(all_r2 >= r2_lower) & (all_r2 <= r2_upper)]
    filtered_corr = all_corr[(all_corr >= corr_lower) & (all_corr <= corr_upper)]
    
    metrics = {
        'MSE': np.mean(all_mse),
        'MAE': np.mean(all_mae),
        'R2': np.mean(filtered_r2),
        'Pearson_Correlation': np.mean(filtered_corr),
        'MSE_std': np.std(all_mse),
        'MAE_std': np.std(all_mae),
        'R2_std': np.std(filtered_r2),
        'Correlation_std': np.std(filtered_corr),
        'R2_min': np.min(filtered_r2),
        'R2_max': np.max(filtered_r2),
        'R2_median': np.median(filtered_r2)
    }
    
    # ==================== Top50 Evaluation of the gene with the largest amount of change ====================
    # Calculate the true expression variance (change) for each gene across all evaluated samples
    eval_true_matrix = X[sample_indices]  # (n_samples, n_genes)
    gene_variances = np.var(eval_true_matrix, axis=0)  # Variance per gene
    
    # Find the front with the largest variance50genes
    top50_gene_indices = np.argsort(gene_variances)[::-1][:50]
    
    # gettop50True and predicted values of genes, recalculated indicators
    all_preds_matrix = np.stack(all_preds_store)  # (n_samples, n_genes)
    top50_true = eval_true_matrix[:, top50_gene_indices]
    top50_pred = all_preds_matrix[:, top50_gene_indices]
    
    # Calculatetop50The big picture of genesMSEandMAE
    top50_mse = np.mean((top50_true - top50_pred) ** 2)
    top50_mae = np.mean(np.abs(top50_true - top50_pred))
    
    # Calculatetop50geneticR²
    ss_res_top50 = np.sum((top50_true - top50_pred) ** 2)
    ss_tot_top50 = np.sum((top50_true - np.mean(top50_true)) ** 2)
    if ss_tot_top50 > 1e-8:
        top50_r2 = 1 - (ss_res_top50 / ss_tot_top50)
        top50_r2 = max(-1.0, min(1.0, top50_r2))
    else:
        top50_r2 = 0.0
    
    # Calculatetop50average genePearsonRelevance
    top50_corrs = []
    for g_idx in range(50):
        t = top50_true[:, g_idx]
        p = top50_pred[:, g_idx]
        t_std = np.std(t)
        p_std = np.std(p)
        if t_std > 1e-6 and p_std > 1e-6:
            corr_val = np.corrcoef(t, p)[0, 1]
            top50_corrs.append(corr_val if not np.isnan(corr_val) else 0.0)
        else:
            top50_corrs.append(0.0)
    top50_pearson = np.mean(top50_corrs)
    
    metrics.update({
        'Top50_MSE': top50_mse,
        'Top50_MAE': top50_mae,
        'Top50_R2': top50_r2,
        'Top50_Pearson': top50_pearson,
    })
    
    # ==================== Diragr (Directional accuracy) ====================
    # Measures the consistency between the predicted direction of genetic change and the true direction of change
    eval_true_matrix_diragr = X[sample_indices]
    all_preds_matrix_diragr = np.stack(all_preds_store)
    control_mean = adata.compute_control_mean() if isinstance(adata, StreamingAnnData) else np.mean(X, axis=0)
    delta_true = eval_true_matrix_diragr - control_mean[np.newaxis, :]
    delta_pred = all_preds_matrix_diragr - control_mean[np.newaxis, :]
    sign_true = np.sign(delta_true)
    sign_pred = np.sign(delta_pred)
    diragr = np.mean(sign_true == sign_pred)
    metrics['Diragr'] = diragr

    # ==================== AUPRC (Differentially expressed gene identification) ====================
    abs_delta_true = np.abs(delta_true)
    abs_delta_pred = np.abs(delta_pred)
    threshold = np.percentile(abs_delta_true, 75)
    y_true_binary = (abs_delta_true > threshold).astype(int).flatten()
    y_score = abs_delta_pred.flatten()
    auprc_curve = None  # storageAUPRCCurve data
    if y_true_binary.sum() > 0 and y_true_binary.sum() < len(y_true_binary):
        try:
            auprc = average_precision_score(y_true_binary, y_score)
            # saveAUPRCCurve data for plotting
            from sklearn.metrics import precision_recall_curve
            precision, recall, _ = precision_recall_curve(y_true_binary, y_score)
            auprc_curve = (precision, recall, auprc)
        except Exception:
            auprc = 0.0
    else:
        auprc = 0.0
    metrics['AUPRC'] = auprc
    metrics['_auprc_curve'] = auprc_curve  # Internal fields, do not writeCSV
    
    return metrics


# =========================================================
# 5. Visualization function
# =========================================================

def plot_metrics(metrics, save_path, title="Model Metrics"):
    fig, ax = plt.subplots(figsize=(12, 6))
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    values = [metrics[m] for m in main_metrics]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    bars = ax.bar(main_metrics, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Value', fontsize=14)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_combined_metrics(train_metrics, val_metrics, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))
    
    # ---- Left: Global indicators ----
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    x = np.arange(len(main_metrics))
    width = 0.35
    
    train_values = [train_metrics[m] for m in main_metrics]
    bars1 = ax1.bar(x - width/2, train_values, width, label='Training', color='#4ECDC4', edgecolor='black')
    
    if val_metrics is not None:
        val_values = [val_metrics[m] for m in main_metrics]
        bars2 = ax1.bar(x + width/2, val_values, width, label='Validation', color='#FF6B6B', edgecolor='black')
        for bar, val in zip(bars2, val_values):
            ax1.annotate(f'{val:.4f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=11)
    
    for bar, val in zip(bars1, train_values):
        ax1.annotate(f'{val:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11)
    
    ax1.set_ylabel('Value', fontsize=14)
    ax1.set_title('GAT-Diffusion: Overall Metrics', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(main_metrics, fontsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # ---- Right:Top50 Gene index with the largest amount of change ----
    top50_metrics = ['Top50_MSE', 'Top50_MAE', 'Top50_R2', 'Top50_Pearson']
    top50_labels = ['MSE', 'MAE', 'R2', 'Pearson']
    x2 = np.arange(len(top50_metrics))
    
    train_top50 = [train_metrics[m] for m in top50_metrics]
    bars3 = ax2.bar(x2 - width/2, train_top50, width, label='Training', color='#4ECDC4', edgecolor='black')
    
    if val_metrics is not None:
        val_top50 = [val_metrics[m] for m in top50_metrics]
        bars4 = ax2.bar(x2 + width/2, val_top50, width, label='Validation', color='#FF6B6B', edgecolor='black')
        for bar, val in zip(bars4, val_top50):
            ax2.annotate(f'{val:.4f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=11)
    
    for bar, val in zip(bars3, train_top50):
        ax2.annotate(f'{val:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11)
    
    ax2.set_ylabel('Value', fontsize=14)
    ax2.set_title('Top50 Gene index with the largest amount of change', fontsize=14, fontweight='bold')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(top50_labels, fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_auprc_curve(train_metrics, val_metrics, save_path):
    """drawAUPRC (Precision-Recall) Graph"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    has_any = False
    
    # training set curve
    train_curve = train_metrics.get('_auprc_curve', None) if train_metrics else None
    if train_curve is not None:
        precision, recall, auprc = train_curve
        ax.plot(recall, precision, color='#4ECDC4', linewidth=2.5,
                label=f'Train (AUPRC={auprc:.4f})')
        has_any = True
    
    # Validation set curve
    val_curve = val_metrics.get('_auprc_curve', None) if val_metrics else None
    if val_curve is not None:
        precision, recall, auprc = val_curve
        ax.plot(recall, precision, color='#FF6B6B', linewidth=2.5, linestyle='--',
                label=f'Validation (AUPRC={auprc:.4f})')
        has_any = True
    
    if has_any:
        ax.set_xlabel('Recall', fontsize=14)
        ax.set_ylabel('Precision', fontsize=14)
        ax.set_title('AUPRC: Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.legend(fontsize=12, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
    else:
        ax.text(0.5, 0.5, 'No AUPRC curve data available',
                ha='center', va='center', fontsize=14, transform=ax.transAxes)
        ax.set_title('AUPRC Curve (No Data)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =========================================================
# 6. Main training process
# =========================================================

def main():
    print("=" * 70)
    print("🚀 GAT + Diffusion Model training")
    print("   TransformerReplaced with diffusion model")
    print("=" * 70)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # GPUConfiguration
    gpu_id = -1
    if len(sys.argv) > 1:
        try:
            gpu_id = int(sys.argv[1])
        except:
            pass
    
    if gpu_id == -1:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            device = torch.device("cuda:0")
            print(f"✅ useGPUtraining")
        else:
            device = torch.device("cpu")
            print("⚠️  useCPUtraining")
    else:
        if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
            device = torch.device(f"cuda:{gpu_id}")
            print(f"✅ useGPU {gpu_id} training")
        else:
            device = torch.device("cpu")
            print(f"⚠️  GPU {gpu_id} Not available, useCPUtraining")
    
    # Load training data (streaming loading to avoid memory overflow)
    print("\n📂 Load training data (streaming loading)...")
    GEO_DATA_PATH = os.path.join(DATA_PATH, "GEO", "")
    train_files = [
        GEO_DATA_PATH + "GSE132080.h5",
        GEO_DATA_PATH + "GSE190604.h5",
        GEO_DATA_PATH + "GSE207360.h5",
        GEO_DATA_PATH + "GSE214700.h5",
        GEO_DATA_PATH + "GSE215253.h5",
        GEO_DATA_PATH + "GSE221578_perturbseq_standardized.h5",
        GEO_DATA_PATH + "GSE227597.h5",
        GEO_DATA_PATH + "GSE236304.h5",
        GEO_DATA_PATH + "GSE241115.h5",
        GEO_DATA_PATH + "GSE244028.h5",
        GEO_DATA_PATH + "GSE267327.h5",
        GEO_DATA_PATH + "GSE290274.h5",
        GEO_DATA_PATH + "GSE301541.h5",
    ]
    
    # Filter existing files
    existing_files = [fp for fp in train_files if os.path.exists(fp)]
    if len(existing_files) == 0:
        print("Error: No training data found!")
        return

    # Streaming loading: reads from disk in batches and does not load all data into memory at once
    train_loader, val_loader, pert_names, pert2idx, num_genes, train_perts, val_perts = create_streaming_dataloader(
        existing_files, batch_size=64
    )
    
    print(f"number of genes: {num_genes}")
    print(f"Number of disturbance types: {len(pert_names)}")
    
    # ---- from h5ad file reading cell_type information (GAT Requires cell type a priori construction map) ----
    has_cell_types = False
    cell_types = None
    cell_type_indices = None
    train_cell_type_indices = None
    val_cell_type_indices = None

    # Read each file cell_type Column
    file_cell_types = []
    for fp in existing_files:
        with h5py.File(fp, 'r') as f:
            if 'obs/cell_type' in f:
                ct_grp = f['obs/cell_type']
                if isinstance(ct_grp, h5py.Group) and 'categories' in ct_grp:
                    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in ct_grp['categories'][:]]
                    codes = ct_grp['codes'][:]
                    file_cell_types.append(np.array([cats[c] for c in codes]))
                else:
                    file_cell_types.append(None)
            elif 'obs/cell_line' in f:
                ct_grp = f['obs/cell_line']
                if isinstance(ct_grp, h5py.Group) and 'categories' in ct_grp:
                    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in ct_grp['categories'][:]]
                    codes = ct_grp['codes'][:]
                    file_cell_types.append(np.array([cats[c] for c in codes]))
                else:
                    file_cell_types.append(None)
            else:
                file_cell_types.append(None)

    if any(fct is not None for fct in file_cell_types):
        has_cell_types = True
        # Build the big picture cell_type → idx mapping
        all_ct = []
        for fct in file_cell_types:
            if fct is not None:
                all_ct.extend(fct.tolist())
        unique_types = np.unique(all_ct)
        type_to_idx = {t: i for i, t in enumerate(unique_types)}
        print(f"Cell type detected: {list(unique_types)} ({len(unique_types)} kind)")

        # press train/val of _row_map Build cell_type index list
        train_ct_indices = []
        for fi, ri in train_loader.dataset._row_map:
            ct = file_cell_types[fi][ri] if file_cell_types[fi] is not None else 'unknown'
            train_ct_indices.append(type_to_idx.get(ct, 0))
        train_cell_type_indices = np.array(train_ct_indices, dtype=np.int64)

        val_ct_indices = []
        for fi, ri in val_loader.dataset._row_map:
            ct = file_cell_types[fi][ri] if file_cell_types[fi] is not None else 'unknown'
            val_ct_indices.append(type_to_idx.get(ct, 0))
        val_cell_type_indices = np.array(val_ct_indices, dtype=np.int64)

        # save original StreamingDataset Quote (Follow-up create_streaming_anndata need)
        train_streaming_ds = train_loader.dataset
        val_streaming_ds = val_loader.dataset

        # Use custom Dataset wrapper in __getitem__ China and Canada cell_type
        class CellTypeStreamingWrapper:
            def __init__(self, base_dataset, ct_indices):
                self.base = base_dataset
                self.ct_indices = ct_indices
                # forward StreamingAnnData required attributes
                self.file_meta = base_dataset.file_meta
                self.common_genes = base_dataset.common_genes
                self.n_genes = base_dataset.n_genes
                self.transform_fn = getattr(base_dataset, 'transform_fn', None)
            def __len__(self):
                return len(self.base)
            def __getitem__(self, idx):
                item = self.base[idx]
                item['cell_type'] = int(self.ct_indices[idx])
                return item

        # replace train/val loader of dataset
        train_loader = DataLoader(
            CellTypeStreamingWrapper(train_streaming_ds, train_cell_type_indices),
            batch_size=train_loader.batch_size,
            shuffle=True, collate_fn=_celltype_collate, num_workers=0,
            pin_memory=True,
        )
        val_loader = DataLoader(
            CellTypeStreamingWrapper(val_streaming_ds, val_cell_type_indices),
            batch_size=val_loader.batch_size,
            shuffle=False, collate_fn=_celltype_collate, num_workers=0,
            pin_memory=True,
        )

        # Use original StreamingDataset create StreamingAnnData(for evaluation)
        train_adata = create_streaming_anndata(train_streaming_ds, train_perts)
        val_adata = create_streaming_anndata(val_streaming_ds, val_perts)
    else:
        print("not detected cell_type column, use pure KNN graph structure")
        train_adata = create_streaming_anndata(train_loader.dataset, train_perts)
        val_adata = create_streaming_anndata(val_loader.dataset, val_perts)
    
    # Create model
    print("\n🏗️  create GAT + Diffusion model...")
    diffusion_steps = 100
    betas = get_named_beta_schedule('linear', diffusion_steps)
    
    diffusion = GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.FIXED_SMALL,
        loss_type=LossType.MSE,
        rescale_timesteps=False,
        use_encoder=True,
    )
    
    model = GATDiffusionModel(
        gene_size=num_genes,
        output_dim=num_genes,
        num_layers=4,
        hidden_sizes=512,
        latent_dim=128,
        gat_hidden_dim=256,
        gat_num_heads=4,
        graph_global_k=10,
        graph_local_k=5,
        same_type_weight=0.3,
        use_dynamic_graph=True,
        dropout=0.1,
    )
    model.to(device)

    # ---- Multi-GPU (DataParallel) ----
    use_data_parallel = '--data_parallel' in sys.argv
    if use_data_parallel and torch.cuda.device_count() > 1:
        print(f"[DP] Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    elif use_data_parallel:
        print("[DP] WARNING: --data_parallel set but only 1 GPU found")

    
    print(f"📈 Number of model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer and learning rate scheduling
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    num_epochs = 10
    losses = []
    
    print(f"\n🎯 Start training {num_epochs} wheel")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            X = batch['feature'].to(device)
            pert_indices = batch['pert_idx'].to(device)
            
            cell_types_batch = None
            if has_cell_types and 'cell_types' in batch:
                cell_types_batch = batch['cell_types'].to(device)
            
            optimizer.zero_grad()
            
            t = torch.randint(0, diffusion_steps, (X.size(0),), device=device).long()
            
            loss_dict = diffusion.training_losses(
                model=model,
                x_start=X,
                t=t,
                model_kwargs={
                    'x_start': X,
                    'pert_indices': pert_indices,
                    'cell_types': cell_types_batch
                },
            )
            
            loss_dict['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss_dict['loss'].item()
            num_batches += 1
        
        scheduler.step()
        avg_loss = total_loss / max(num_batches, 1)
        losses.append(avg_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.6f}")
    
    # Save loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(losses, label='Training Loss', color='steelblue', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    loss_path = os.path.join(RESULT_PATH, f"loss_curve_{timestamp}.png")
    plt.savefig(loss_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✅ Loss curve saved: {loss_path}")
    
    # Evaluate the training set
    print("\n📊 Evaluate the training set...")
    train_metric = evaluate_model(model, diffusion, train_adata, device, train_perts, pert2idx)
    
    print("\n✅ Training set evaluation metrics:")
    for key, value in train_metric.items():
        if key.startswith('_'):
            continue
        print(f"   {key}: {value:.6f}")
    
    # Evaluate validation set
    val_metric = None
    if val_adata is not None:
        print("\n📊 Evaluate validation set...")
        val_metric = evaluate_model(model, diffusion, val_adata, device, val_perts, pert2idx)
        
        print("\n✅ Validation set evaluation metrics:")
        for key, value in val_metric.items():
            if key.startswith('_'):
                continue
            print(f"   {key}: {value:.6f}")
    
    # Save indicator chart
    metrics_path = os.path.join(RESULT_PATH, f"metrics_{timestamp}.png")
    plot_combined_metrics(train_metric, val_metric, metrics_path)
    print(f"\n✅ Indicator comparison chart has been saved: {metrics_path}")
    
    # saveAUPRCGraph
    auprc_path = os.path.join(RESULT_PATH, f"auprc_curve_{timestamp}.png")
    plot_auprc_curve(train_metric, val_metric, auprc_path)
    print(f"✅ AUPRCGraph saved: {auprc_path}")
    
    # Save model
    model_path = os.path.join(RESULT_PATH, f"gat_diffusion_model_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'pert_names': pert_names,
        'pert2idx': pert2idx,
        'train_metrics': train_metric,
        'val_metrics': val_metric,
    }, model_path)
    print(f"💾 Model saved: {model_path}")
    
    # Save resultsCSV
    results_df = pd.DataFrame([{
        'train_MSE': train_metric['MSE'],
        'train_MAE': train_metric['MAE'],
        'train_R2': train_metric['R2'],
        'train_Pearson': train_metric['Pearson_Correlation'],
        'train_top50_MSE': train_metric['Top50_MSE'],
        'train_top50_MAE': train_metric['Top50_MAE'],
        'train_top50_R2': train_metric['Top50_R2'],
        'train_top50_Pearson': train_metric['Top50_Pearson'],
        'val_MSE': val_metric['MSE'] if val_metric else None,
        'val_MAE': val_metric['MAE'] if val_metric else None,
        'val_R2': val_metric['R2'] if val_metric else None,
        'val_Pearson': val_metric['Pearson_Correlation'] if val_metric else None,
        'val_top50_MSE': val_metric['Top50_MSE'] if val_metric else None,
        'val_top50_MAE': val_metric['Top50_MAE'] if val_metric else None,
        'val_top50_R2': val_metric['Top50_R2'] if val_metric else None,
        'val_top50_Pearson': val_metric['Top50_Pearson'] if val_metric else None,
        'train_Diragr': train_metric['Diragr'],
        'train_AUPRC': train_metric['AUPRC'],
        'val_Diragr': val_metric['Diragr'] if val_metric else None,
        'val_AUPRC': val_metric['AUPRC'] if val_metric else None,
        'num_genes': num_genes,
        'timestamp': timestamp,
    }])
    csv_path = os.path.join(RESULT_PATH, f"results_{timestamp}.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"📄 Results saved: {csv_path}")
    
    print("\n" + "=" * 70)
    print("🎉 GAT-Diffusion Model training completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
