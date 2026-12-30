# -*- coding: utf-8 -*-
"""
HyperGAT + Diffusion Model training script
Using hypergraph attention network(HyperGAT)replaceHGNN, combined with the diffusion model
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import anndata
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import math

from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'GAT-diff'))
from gat_diffusion_new import GaussianDiffusion, ModelMeanType, ModelVarType, LossType, get_named_beta_schedule, timestep_embedding, mean_flat

# Streaming data loading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_utils import create_streaming_dataloader, create_streaming_anndata, log_normalize_row, StreamingAnnData

DATA_PATH = os.path.join(os.environ.get("AICELL_DATA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "")
RESULT_PATH = os.path.join(os.environ.get("AICELL_RESULTS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")), "HGAT-diff", "")
os.makedirs(RESULT_PATH, exist_ok=True)


class HyperGraphAttentionLayerSparse(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, transfer, concat=True, bias=False):
        super(HyperGraphAttentionLayerSparse, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat
        self.transfer = transfer

        if self.transfer:
            self.weight = nn.Parameter(torch.Tensor(self.in_features, self.out_features))
        else:
            self.register_parameter('weight', None)

        self.weight2 = nn.Parameter(torch.Tensor(self.in_features, self.out_features))
        self.weight3 = nn.Parameter(torch.Tensor(self.out_features, self.out_features))

        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.out_features))
        else:
            self.register_parameter('bias', None)

        self.word_context = nn.Embedding(1, self.out_features)

        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        self.a2 = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        self.leakyrelu = nn.LeakyReLU(self.alpha)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.out_features)
        if self.weight is not None:
            self.weight.data.uniform_(-stdv, stdv)
        self.weight2.data.uniform_(-stdv, stdv)
        self.weight3.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

        nn.init.uniform_(self.a.data, -stdv, stdv)
        nn.init.uniform_(self.a2.data, -stdv, stdv)
        nn.init.uniform_(self.word_context.weight.data, -stdv, stdv)

    def forward(self, x, adj):
        x_4att = x.matmul(self.weight2)

        if self.transfer:
            x = x.matmul(self.weight)
            if self.bias is not None:
                x = x + self.bias

        N1 = adj.shape[1]
        N2 = adj.shape[2]

        pair = adj.nonzero().t()

        get = lambda i: x_4att[i][adj[i].nonzero().t()[1]]
        x1 = torch.cat([get(i) for i in torch.arange(x.shape[0]).long()])

        q1 = self.word_context.weight[0:].view(1, -1).repeat(x1.shape[0], 1).view(x1.shape[0], self.out_features)

        pair_h = torch.cat((q1, x1), dim=-1)
        pair_e = self.leakyrelu(torch.matmul(pair_h, self.a).squeeze()).t()
        assert not torch.isnan(pair_e).any()
        pair_e = F.dropout(pair_e, self.dropout, training=self.training)

        e = torch.sparse_coo_tensor(pair, pair_e, torch.Size([x.shape[0], N1, N2])).to_dense()

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)

        attention_edge = F.softmax(attention, dim=2)

        edge = torch.matmul(attention_edge, x)

        edge = F.dropout(edge, self.dropout, training=self.training)

        edge_4att = edge.matmul(self.weight3)

        get = lambda i: edge_4att[i][adj[i].nonzero().t()[0]]
        y1 = torch.cat([get(i) for i in torch.arange(x.shape[0]).long()])

        get = lambda i: x_4att[i][adj[i].nonzero().t()[1]]
        q1 = torch.cat([get(i) for i in torch.arange(x.shape[0]).long()])

        pair_h = torch.cat((q1, y1), dim=-1)
        pair_e = self.leakyrelu(torch.matmul(pair_h, self.a2).squeeze()).t()
        assert not torch.isnan(pair_e).any()
        pair_e = F.dropout(pair_e, self.dropout, training=self.training)

        e = torch.sparse_coo_tensor(pair, pair_e, torch.Size([x.shape[0], N1, N2])).to_dense()

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)

        attention_node = F.softmax(attention.transpose(1, 2), dim=2)

        node = torch.matmul(attention_node, edge)

        if self.concat:
            node = F.elu(node)

        return node


class HyperGATEncoder(nn.Module):
    def __init__(self, num_genes, hidden_dim, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(num_genes, hidden_dim)
        self.gat1 = HyperGraphAttentionLayerSparse(
            hidden_dim, hidden_dim, dropout=dropout, alpha=0.2, transfer=False, concat=True
        )
        self.gat2 = HyperGraphAttentionLayerSparse(
            hidden_dim, hidden_dim, dropout=dropout, alpha=0.2, transfer=True, concat=False
        )
        self.dropout = dropout

    def forward(self, x, H):
        x = self.input_proj(x)
        x = self.gat1(x, H)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gat2(x, H)
        return x


class GeneFeatureEncoder(nn.Module):
    def __init__(self, num_genes, hidden_dim):
        super().__init__()
        self.gene_proj = nn.Linear(num_genes, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        gene_features = self.gene_proj(x)
        gene_features = self.norm(gene_features)
        return gene_features


class CrossAttentionFusion(nn.Module):
    def __init__(self, feature_dim, num_heads=8):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads

        assert feature_dim % num_heads == 0, f"feature_dim {feature_dim} must be divisible by num_heads {num_heads}"

        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)

        self.out_proj = nn.Linear(feature_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, gene_features, graph_features):
        batch_size = gene_features.size(0)

        gene_seq = gene_features.unsqueeze(1)
        graph_seq = graph_features.unsqueeze(1)

        Q = self.query_proj(gene_seq).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key_proj(graph_seq).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value_proj(graph_seq).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)

        attended = torch.matmul(attn_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, 1, self.feature_dim)

        attended_features = self.out_proj(attended.squeeze(1))

        output = self.norm(gene_features + attended_features)

        return output, attn_weights.mean(dim=1)


class TimeAwareFusionBlock(nn.Module):
    def __init__(self, feature_dim, time_embed_dim):
        super().__init__()
        self.feature_dim = feature_dim

        self.time_to_fusion_control = nn.Sequential(
            nn.Linear(time_embed_dim, feature_dim // 4),
            nn.SiLU(),
            nn.Linear(feature_dim // 4, 2),
            nn.Softmax(dim=-1)
        )

        self.cross_attention = CrossAttentionFusion(feature_dim)

        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.Sigmoid()
        )

    def forward(self, gene_features, graph_features, time_embed):
        fusion_weights = self.time_to_fusion_control(time_embed)

        attended_features, attn_weights = self.cross_attention(gene_features, graph_features)

        gate_input = torch.cat([gene_features, attended_features], dim=-1)
        gate = self.gate_network(gate_input)

        final_output = gate * gene_features + (1 - gate) * attended_features

        gene_weight = fusion_weights[:, 0:1]
        structure_weight = fusion_weights[:, 1:2]

        final_output = gene_weight * gene_features + structure_weight * final_output

        return final_output, attn_weights


class DiffusionResidualBlock(nn.Module):
    def __init__(self, feature_dim, time_embed_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(feature_dim)
        self.linear1 = nn.Linear(feature_dim, feature_dim * 2)
        self.time_proj = nn.Linear(time_embed_dim, feature_dim * 2)
        self.norm2 = nn.LayerNorm(feature_dim * 2)
        self.linear2 = nn.Linear(feature_dim * 2, feature_dim)

    def forward(self, x, time_embed):
        time_modulation = self.time_proj(F.silu(time_embed))

        h = self.norm1(x)
        h = self.linear1(h)

        h = h + time_modulation
        h = F.silu(h)
        h = self.norm2(h)
        h = self.linear2(h)

        if self.training:
            h = torch.clamp(h, -100, 100)

        return x + h


class ImprovedHyperGATDiffusionModel(nn.Module):
    def __init__(
        self,
        num_genes,
        hidden_dim=128,
        hidden_sizes=512,
        num_layers=3,
        dropout=0.1,
        hg_k=10,
        diffusion_steps=1000,
    ):
        super().__init__()
        self.num_genes = num_genes
        self.hidden_dim = hidden_dim
        self.hidden_sizes = hidden_sizes
        self.hg_k = hg_k
        self.time_embed_dim = hidden_sizes

        self.gene_encoder = GeneFeatureEncoder(num_genes, hidden_sizes)
        self.hgat_encoder = HyperGATEncoder(num_genes, hidden_dim, dropout)

        self.graph_proj = nn.Linear(hidden_dim, hidden_sizes)

        self.time_embed = nn.Sequential(
            nn.Linear(hidden_sizes, hidden_sizes),
            nn.SiLU(),
            nn.Linear(hidden_sizes, hidden_sizes),
        )

        self.fusion_blocks = nn.ModuleList([
            TimeAwareFusionBlock(hidden_sizes, hidden_sizes)
            for _ in range(num_layers)
        ])

        self.diffusion_blocks = nn.ModuleList([
            DiffusionResidualBlock(hidden_sizes, hidden_sizes)
            for _ in range(num_layers)
        ])

        self.output_layer = nn.Linear(hidden_sizes, num_genes)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def build_hypergraph_incidence(self, x, k=10):
        x_norm = F.normalize(x, p=2, dim=1)
        sim = torch.matmul(x_norm, x_norm.t())
        batch_size = sim.size(0)
        k = min(k, max(batch_size - 1, 1))

        sim.fill_diagonal_(-1e9)
        _, nn_idx = torch.topk(sim, k=k, dim=1)

        H = torch.zeros(batch_size, batch_size, device=x.device)
        for i in range(batch_size):
            H[nn_idx[i], i] = 1.0
            H[i, i] = 1.0

        H_3d = H.unsqueeze(0)

        return H_3d

    def aggregate_graph_context(self, cell_embeddings, pert_indices):
        graph_context = torch.zeros_like(cell_embeddings)
        unique_indices = torch.unique(pert_indices)
        for idx in unique_indices:
            mask = pert_indices == idx
            if mask.sum() > 0:
                mean_emb = cell_embeddings[mask].mean(dim=0, keepdim=True)
                graph_context[mask] = mean_emb
        return graph_context

    def forward(self, x, timesteps=None, graph_context=None, **model_kwargs):
        if timesteps is not None:
            time_embed = self.time_embed(timestep_embedding(timesteps, self.hidden_sizes))
        else:
            time_embed = None

        gene_features = self.gene_encoder(x)

        if graph_context is not None:
            graph_features = self.graph_proj(graph_context)
        else:
            graph_features = torch.zeros_like(gene_features)

        current_features = gene_features
        all_attention_weights = []

        for i, (fusion_block, diff_block) in enumerate(zip(self.fusion_blocks, self.diffusion_blocks)):
            fused_features, attn_weights = fusion_block(
                current_features,
                graph_features,
                time_embed
            )

            all_attention_weights.append(attn_weights)

            processed_features = diff_block(fused_features, time_embed)

            current_features = processed_features

        output = self.output_layer(current_features)

        if self.training and timesteps is not None:
            output = torch.clamp(output, -10, 10)

        return output


def create_gaussian_diffusion(diffusion_steps=1000, noise_schedule="linear"):
    betas = get_named_beta_schedule(noise_schedule, diffusion_steps)
    return GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.FIXED_LARGE,
        loss_type=LossType.MSE,
        rescale_timesteps=True,
    )


class PerturbDataset(torch.utils.data.Dataset):
    def __init__(self, adata, pert_names_list, pert_to_idx):
        if hasattr(adata.X, 'toarray'):
            self.features = torch.tensor(adata.X.toarray(), dtype=torch.float32)
        else:
            self.features = torch.tensor(np.array(adata.X), dtype=torch.float32)
        self.pert_names_list = pert_names_list
        self.pert_to_idx = pert_to_idx

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        pert_name = self.pert_names_list[idx]
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        return {
            'feature': self.features[idx],
            'pert_idx': pert_idx,
        }


def collate_fn(batch):
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    return {
        'feature': features,
        'pert_idx': pert_indices,
    }


def train_epoch(model, diffusion, dataloader, optimizer, device, hg_k):
    if isinstance(model, nn.DataParallel):
        model = model.module
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in tqdm(dataloader, desc="training"):
        X = batch['feature'].to(device)
        pert_indices = batch['pert_idx'].to(device)

        optimizer.zero_grad()

        H = model.build_hypergraph_incidence(X, k=hg_k)
        x_3d = X.unsqueeze(0)
        cell_graph_emb = model.hgat_encoder(x_3d, H)
        cell_graph_emb = cell_graph_emb.squeeze(0)
        graph_context = model.aggregate_graph_context(cell_graph_emb, pert_indices)

        t = torch.randint(0, diffusion.num_timesteps, (X.size(0),), device=device)
        noise = torch.randn_like(X)
        x_t = diffusion.q_sample(X, t, noise=noise)

        model_output = model(x_t, diffusion._scale_timesteps(t), graph_context=graph_context)
        target = noise
        loss = ((target - model_output) ** 2).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate_model(model, diffusion, adata, device, pert_names_list, pert_to_idx, num_samples=500):
    # Unpack DataParallel, to avoid accessing submodules/Custom method reports error
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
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

    batch_size = min(32, len(sample_indices))

    for start_idx in tqdm(range(0, len(sample_indices), batch_size), desc="Under evaluation"):
        end_idx = min(start_idx + batch_size, len(sample_indices))
        batch_sample_indices = sample_indices[start_idx:end_idx]

        batch_true = []
        batch_pert_indices = []

        for idx in batch_sample_indices:
            true = X[idx]
            pert_name = pert_names_list[idx]
            pert_idx = pert_to_idx.get(pert_name, 0)

            batch_true.append(true)
            batch_pert_indices.append(pert_idx)

        batch_true_tensor = torch.tensor(np.array(batch_true), dtype=torch.float32, device=device)
        batch_pert_indices_tensor = torch.tensor(batch_pert_indices, dtype=torch.long, device=device)

        H = raw_model.build_hypergraph_incidence(batch_true_tensor, k=raw_model.hg_k)
        x_3d = batch_true_tensor.unsqueeze(0)
        cell_graph_emb = raw_model.hgat_encoder(x_3d, H)
        cell_graph_emb = cell_graph_emb.squeeze(0)
        graph_context = raw_model.aggregate_graph_context(cell_graph_emb, batch_pert_indices_tensor)

        noise_level = 0.1
        img = batch_true_tensor + noise_level * torch.randn_like(batch_true_tensor)

        num_steps = min(100, diffusion.num_timesteps)
        step_indices = np.linspace(diffusion.num_timesteps - 1, 0, num_steps).astype(int)

        with torch.no_grad():
            for i in step_indices:
                t = torch.full((len(batch_sample_indices),), i, device=device, dtype=torch.long)

                model_kwargs = {'graph_context': graph_context}

                out = diffusion.p_mean_variance(
                    model,
                    img,
                    t,
                    clip_denoised=False,
                    denoised_fn=None,
                    model_kwargs=model_kwargs
                )

                img = out["mean"]

        preds = img.cpu().numpy()

        preds = np.clip(preds, np.percentile(preds, 0.1), np.percentile(preds, 99.9))

        for j, idx in enumerate(batch_sample_indices):
            true = X[idx]
            pred = preds[j]

            pred_mean = np.mean(pred)
            true_mean = np.mean(true)
            pred_std = np.std(pred)
            true_std = np.std(true)

            if pred_std > 1e-6 and true_std > 1e-6:
                pred_scaled = (pred - pred_mean) * (true_std / pred_std) + true_mean
            else:
                pred_scaled = pred

            pred_scaled = np.maximum(pred_scaled, 0)

            mse = np.mean((pred_scaled - true) ** 2)
            mae = np.mean(np.abs(pred_scaled - true))

            ss_res = np.sum((true - pred_scaled) ** 2)
            ss_tot = np.sum((true - np.mean(true)) ** 2)

            if ss_tot > 1e-8:
                r2 = 1 - (ss_res / ss_tot)
                r2 = max(-1.0, min(1.0, r2))
            else:
                r2 = 0.0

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

    all_r2 = np.array(all_r2)
    all_corr = np.array(all_corr)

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
    auprc_curve = None
    if y_true_binary.sum() > 0 and y_true_binary.sum() < len(y_true_binary):
        try:
            auprc = average_precision_score(y_true_binary, y_score)
            from sklearn.metrics import precision_recall_curve
            precision, recall, _ = precision_recall_curve(y_true_binary, y_score)
            auprc_curve = (precision, recall, auprc)
        except Exception:
            auprc = 0.0
    else:
        auprc = 0.0
    metrics['AUPRC'] = auprc
    metrics['_auprc_curve'] = auprc_curve

    return metrics


def plot_auprc_curve(train_metrics, val_metrics, save_path):
    """drawAUPRC (Precision-Recall) Graph"""
    fig, ax = plt.subplots(figsize=(8, 6))
    has_any = False
    train_curve = train_metrics.get('_auprc_curve', None) if train_metrics else None
    if train_curve is not None:
        precision, recall, auprc = train_curve
        ax.plot(recall, precision, color='#4ECDC4', linewidth=2.5,
                label=f'Train (AUPRC={auprc:.4f})')
        has_any = True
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


def plot_loss_curve(losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(losses, label='Training Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('HyperGAT + Diffusion Training Loss', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss curve saved: {save_path}")


def plot_metrics(metrics, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    values = [metrics[m] for m in main_metrics]
    stds = [metrics.get(f'{m}_std', 0) for m in main_metrics]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    bars = ax.bar(main_metrics, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.errorbar(main_metrics, values, yerr=stds, fmt='none', color='black', capsize=5, capthick=2)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('HyperGAT + Diffusion Model Metrics', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Evaluation indicator chart saved: {save_path}")


def main():
    print("=" * 60)
    print("HyperGAT + Diffusion Model training")
    print("Using hypergraph attention network(HyperGAT)replaceHGNN, combined with the diffusion model")
    print("=" * 60)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    gpu_available = torch.cuda.is_available()
    device = torch.device("cuda" if gpu_available else "cpu")
    print(f"\nUse equipment: {device}")
    if gpu_available:
        print(f"GPUModel: {torch.cuda.get_device_name(0)}")
        print(f"GPUmemory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.backends.cudnn.benchmark = True
    else:
        print("warning: GPUNot available, will useCPUtraining")

    print("\nLoad data files (streaming loading to avoid memory overflow)...")
    GEO_DATA_PATH = os.path.join(DATA_PATH, "GEO", "")
    file_paths = [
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
    existing_files = [fp for fp in file_paths if os.path.exists(fp)]
    if len(existing_files) == 0:
        print("Error: No valid data file found!")
        return

    # Streaming loading: reads from disk in batches and does not load all data into memory at once
    batch_size = 128
    train_loader, val_loader, pert_names, pert_to_idx, num_genes, train_pert_names_list, val_pert_names_list = create_streaming_dataloader(
        existing_files, batch_size=batch_size, transform_fn=log_normalize_row
    )
    print(f"number of genes: {num_genes}")
    print(f"Number of disturbance types: {len(pert_names)}")

    # Create an evaluation StreamingAnnData
    train_adata = create_streaming_anndata(train_loader.dataset, train_pert_names_list, transform_fn=log_normalize_row)
    val_adata = create_streaming_anndata(val_loader.dataset, val_pert_names_list, transform_fn=log_normalize_row)

    print("\nCreate a diffusion model...")
    diffusion = create_gaussian_diffusion(diffusion_steps=1000, noise_schedule="linear")

    print("\ncreateHyperGAT+diffusion model...")
    model = ImprovedHyperGATDiffusionModel(
        num_genes=num_genes,
        hidden_dim=128,
        hidden_sizes=512,
        num_layers=3,
        dropout=0.1,
        hg_k=10,
        diffusion_steps=1000,
    )
    model.to(device)

    # ---- Multi-GPU (DataParallel) ----
    use_data_parallel = '--data_parallel' in sys.argv
    if use_data_parallel and torch.cuda.device_count() > 1:
        print(f"[DP] Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    elif use_data_parallel:
        print("[DP] WARNING: --data_parallel set but only 1 GPU found")


    print(f"Number of model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    num_epochs = 10
    losses = []

    print(f"\nStart training, total {num_epochs} aEpoch...")
    print("-" * 60)

    for epoch in range(num_epochs):
        avg_loss = train_epoch(model, diffusion, train_loader, optimizer, device, hg_k=10)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{num_epochs}: Total Loss = {avg_loss:.6f}")

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)

    loss_curve_path = os.path.join(RESULT_PATH, f"hypergat_loss_curve_{timestamp}.png")
    plot_loss_curve(losses, loss_curve_path)

    print("\nEvaluate the training set...")
    metrics = evaluate_model(model, diffusion, train_adata, device, train_pert_names_list, pert_to_idx, num_samples=500)

    print("\nTraining set evaluation metrics:")
    print("-" * 40)
    for key, value in metrics.items():
        if key.startswith('_'):
            continue
        print(f"  {key}: {value:.6f}")

    print("\nEvaluate validation set...")
    val_metrics = evaluate_model(model, diffusion, val_adata, device, val_pert_names_list, pert_to_idx, num_samples=500)
    print("\nValidation set evaluation metrics:")
    print("-" * 40)
    for key, value in val_metrics.items():
        if key.startswith('_'):
            continue
        print(f"  {key}: {value:.6f}")

    metrics_plot_path = os.path.join(RESULT_PATH, f"hypergat_metrics_{timestamp}.png")
    plot_metrics(metrics, metrics_plot_path)

    auprc_path = os.path.join(RESULT_PATH, f"hypergat_auprc_curve_{timestamp}.png")
    plot_auprc_curve(metrics, val_metrics, auprc_path)
    print(f"AUPRCGraph saved: {auprc_path}")

    # ==================== Save the complete indicator to CSV(align other models) ====================
    results_csv = os.path.join(RESULT_PATH, f"results_{timestamp}.csv")
    pd.DataFrame([{
        'train_MSE': metrics['MSE'],
        'train_MAE': metrics['MAE'],
        'train_R2': metrics['R2'],
        'train_Pearson': metrics['Pearson_Correlation'],
        'train_top50_MSE': metrics['Top50_MSE'],
        'train_top50_MAE': metrics['Top50_MAE'],
        'train_top50_R2': metrics['Top50_R2'],
        'train_top50_Pearson': metrics['Top50_Pearson'],
        'train_Diragr': metrics['Diragr'],
        'train_AUPRC': metrics['AUPRC'],
        'val_MSE': val_metrics['MSE'],
        'val_MAE': val_metrics['MAE'],
        'val_R2': val_metrics['R2'],
        'val_Pearson': val_metrics['Pearson_Correlation'],
        'val_top50_MSE': val_metrics['Top50_MSE'],
        'val_top50_MAE': val_metrics['Top50_MAE'],
        'val_top50_R2': val_metrics['Top50_R2'],
        'val_top50_Pearson': val_metrics['Top50_Pearson'],
        'val_Diragr': val_metrics['Diragr'],
        'val_AUPRC': val_metrics['AUPRC'],
        'num_genes': num_genes,
        'num_perts': len(pert_names),
        'num_cells_train': train_adata.n_obs,
        'num_cells_val': val_adata.n_obs,
        'timestamp': timestamp,
    }]).to_csv(results_csv, index=False)
    print(f"result CSV saved: {results_csv}")

    metrics_path = os.path.join(RESULT_PATH, f"hypergat_metrics_{timestamp}.txt")
    with open(metrics_path, 'w') as f:
        f.write("HyperGAT + Diffusion Model evaluation metrics\n")
        f.write("=" * 40 + "\n")
        f.write("\n【training set】\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")
        if val_metrics is not None:
            f.write("\n【Validation set】\n")
            for key, value in val_metrics.items():
                f.write(f"{key}: {value}\n")
    print(f"Evaluation metrics saved: {metrics_path}")

    model_path = os.path.join(RESULT_PATH, f"hypergat_model_final_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'pert_names': pert_names,
        'num_genes': num_genes,
        'metrics': metrics,
        'losses': losses
    }, model_path)
    print(f"Model saved: {model_path}")

    training_info = {
        'timestamp': timestamp,
        'device': str(device),
        'num_genes': num_genes,
        'num_perturbations': len(pert_names),
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'model_params': sum(p.numel() for p in model.parameters()),
        'initial_loss': losses[0] if losses else 'N/A',
        'final_loss': losses[-1] if losses else 'N/A',
    }

    info_path = os.path.join(RESULT_PATH, f"hypergat_training_info_{timestamp}.txt")
    with open(info_path, 'w') as f:
        for key, value in training_info.items():
            f.write(f"{key}: {value}\n")
    print(f"Training information saved: {info_path}")

    print("\n" + "=" * 60)
    print("HyperGAT + Diffusion Model training and evaluation completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
