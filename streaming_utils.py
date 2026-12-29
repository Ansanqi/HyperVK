"""
Streaming data loading helpers for H5/H5AD inputs.
StreamingDataset reads rows from disk instead of concatenating entire files in memory.
"""

import os
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset


def log_normalize_row(row):
    """
    Apply per-row CPM + log1p normalization for the diffusion model variants.

    Negative inputs are clipped because they may already be transformed.
    Zero rows remain zero; NaNs are replaced with zero.
    """
    # Normalized data (with negative values):clip to a reasonable range, skip log1p
    if np.any(row < 0):
        result = np.clip(row, -10.0, 20.0).astype(np.float32)
    else:
        row_sum = row.sum()
        if row_sum > 0:
            with np.errstate(invalid='ignore', divide='ignore'):
                result = np.log1p((row / row_sum) * 1e4).astype(np.float32)
        else:
            result = row.astype(np.float32)
    # NaN Troubleshooting: Make sure not to pass it into the model NaN
    nan_mask = np.isnan(result)
    if nan_mask.any():
        result[nan_mask] = 0.0
    return result


def _open_h5(path):
    """open h5ad file (as h5py File), light operation"""
    return h5py.File(path, 'r')


def _read_var_names(f):
    """Read a list of gene names"""
    if 'var/_index' in f:
        return [v.decode() if isinstance(v, bytes) else str(v) for v in f['var/_index'][:]]
    return None


def _count_rows(f):
    """Number of lines read"""
    if 'X' in f:
        X = f['X']
        if isinstance(X, h5py.Group):
            # sparse CSR
            return len(X['indptr'][:]) - 1
        else:
            return X.shape[0]
    return 0


def _read_obs_column(f, col_name, n_rows):
    """read obs column, processing categorical and common types"""
    if f'obs/{col_name}' in f:
        grp = f[f'obs/{col_name}']
        if isinstance(grp, h5py.Group) and 'categories' in grp:
            cats = [c.decode() if isinstance(c, bytes) else str(c) for c in grp['categories'][:]]
            codes = grp['codes'][:]
            return np.array([cats[c] for c in codes])
        elif isinstance(grp, h5py.Dataset):
            data = grp[:]
            if data.dtype.kind in ('O', 'S'):
                return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in data])
            return data
    return np.array(['unknown'] * n_rows)


def stream_read_row(f, row_idx, n_genes):
    """from h5py Read a single line of gene expression data from the file and return numpy array (n_genes,)"""
    X = f['X']
    if isinstance(X, h5py.Group):
        # sparse CSR
        indptr_ds = X['indptr']
        data_ds = X['data']
        indices_ds = X['indices']
        start = indptr_ds[row_idx]
        end = indptr_ds[row_idx + 1]
        vals = data_ds[start:end]
        cols = indices_ds[start:end]
        row = np.zeros(n_genes, dtype=np.float32)
        row[cols] = vals
        return row
    else:
        # dense
        return X[row_idx, :].astype(np.float32)


def stream_read_batch(f, row_indices, n_genes):
    """from h5py Read multiple lines in batches from the file and return numpy array (batch_size, n_genes)"""
    result = np.zeros((len(row_indices), n_genes), dtype=np.float32)
    X = f['X']
    if isinstance(X, h5py.Group):
        indptr_ds = X['indptr']
        data_ds = X['data']
        indices_ds = X['indices']
        for i, row_idx in enumerate(row_indices):
            start = indptr_ds[row_idx]
            end = indptr_ds[row_idx + 1]
            vals = data_ds[start:end]
            cols = indices_ds[start:end]
            result[i, cols] = vals
    else:
        for i, row_idx in enumerate(row_indices):
            result[i] = X[row_idx, :]
    return result


def load_metadata_from_files(file_paths):
    """
    Only metadata (gene name, perturbation name, cell number) is loaded, and the expression matrix is not loaded.
    
    Return:
        file_meta: list of dicts, each with:
            'path', 'n_rows', 'gene_col' (pert name col),
            'h5' (open h5py handle), 'n_genes'
        all_var_names: List of gene names common to all files (intersection)
        global_pert_names: Union of perturbation names in all files
        total_rows: Total number of rows
    """
    file_meta = []
    all_var_sets = []
    
    for fp in file_paths:
        if not os.path.exists(fp):
            print(f"  Skip non-existent files: {fp}")
            continue
        print(f"  scan: {fp}")
        h5 = _open_h5(fp)
        n_rows = _count_rows(h5)
        var_names = _read_var_names(h5)
        
        if var_names is not None:
            all_var_sets.append(set(var_names))
        
        # Detect perturbation list:gene > target_gene
        gene_col = None
        if 'obs/gene' in h5:
            gene_col = 'gene'
        elif 'obs/target_gene' in h5:
            gene_col = 'target_gene'
        
        file_meta.append({
            'path': fp,
            'h5': h5,
            'n_rows': n_rows,
            'n_genes': len(var_names) if var_names else 0,
            'var_names': var_names,
            'gene_col': gene_col,
            'gene_names': _read_obs_column(h5, gene_col, n_rows) if gene_col else None,
        })
        print(f"    {n_rows} cells x {len(var_names)} genes")
    
    # Get the intersection of gene names of all files (join='inner')
    if all_var_sets:
        common_genes = sorted(all_var_sets[0].intersection(*all_var_sets[1:]))
    else:
        common_genes = file_meta[0]['var_names'][:]
    
    # Create gene names for each file→index mapping
    for meta in file_meta:
        if meta['var_names'] is not None:
            gene_to_local = {g: i for i, g in enumerate(meta['var_names'])}
            meta['gene_to_local'] = gene_to_local
            meta['common_gene_indices'] = np.array(
                [gene_to_local.get(g, -1) for g in common_genes], dtype=np.int64
            )
            meta['common_genes'] = common_genes
    
    # Collect all disturbance names
    all_gene_names = []
    for meta in file_meta:
        if meta['gene_names'] is not None:
            all_gene_names.extend(meta['gene_names'].tolist())
    global_pert_names = sorted(set(all_gene_names))
    
    total_rows = sum(m['n_rows'] for m in file_meta)
    print(f"  total: {total_rows} cells, {len(common_genes)} common genes, {len(global_pert_names)} unique perturbations")
    
    return file_meta, common_genes, global_pert_names, total_rows


class StreamingDataset(Dataset):
    """
    Streaming datasets: from multiple h5ad Read data row by row from the file without loading the entire matrix into memory.
    
    with PerturbDataset Fully compatible interface:
        dataset[idx] → {'feature': tensor, 'pert_idx': int}
    
    Usage:
        file_meta, common_genes, pert_names, total = load_metadata_from_files(file_paths)
        pert_to_idx = {n: i for i, n in enumerate(pert_names)}
        dataset = StreamingDataset(file_meta, common_genes, pert_to_idx)
        dataloader = DataLoader(dataset, batch_size=128, collate_fn=streaming_collate_fn)
    """
    
    def __init__(self, file_meta, common_genes, pert_to_idx, row_subset=None, transform_fn=None):
        """
        Args:
            file_meta: load_metadata_from_files returned file_meta
            common_genes: List of shared gene names
            pert_to_idx: {pert_name: idx} mapping
            row_subset: Optional, use only part of the row (for train/val split).
                        Format: list of (file_idx, local_row_idx)
            transform_fn: Optional, perform post-processing (such as logarithmic normalization) on each row of features, the signature is fn(row: np.ndarray) -> np.ndarray
        """
        self.file_meta = file_meta
        self.common_genes = common_genes
        self.n_genes = len(common_genes)
        self.pert_to_idx = pert_to_idx
        self.transform_fn = transform_fn
        
        if row_subset is not None:
            self._row_map = row_subset
        else:
            self._row_map = []
            for fi, meta in enumerate(file_meta):
                for ri in range(meta['n_rows']):
                    self._row_map.append((fi, ri))
    
    def _get_h5(self, file_idx):
        """Delayed opening h5 files (avoid fork after fd invalid)"""
        meta = self.file_meta[file_idx]
        if meta['h5'] is None or not meta['h5'].id:
            meta['h5'] = _open_h5(meta['path'])
        return meta['h5']
    
    def __len__(self):
        return len(self._row_map)
    
    def __getitem__(self, idx):
        file_idx, local_idx = self._row_map[idx]
        meta = self.file_meta[file_idx]
        
        # Read a row (only common genes, in uniform order)
        common_indices = meta['common_gene_indices']
        h5 = self._get_h5(file_idx)
        
        # Read raw rows (all genes)
        full_row = stream_read_row(h5, local_idx, meta['n_genes'])
        # Extract common gene subsets
        feature = full_row[common_indices]
        
        # Apply post-processing (such as log normalization)
        if self.transform_fn is not None:
            feature = self.transform_fn(feature)
        
        # perturbation index
        if meta['gene_names'] is not None:
            pert_name = str(meta['gene_names'][local_idx])
        else:
            pert_name = 'unknown'
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        
        return {
            'feature': torch.tensor(feature, dtype=torch.float32),
            'pert_idx': pert_idx,
        }
    
    def close(self):
        """Close all h5 file handle"""
        for meta in self.file_meta:
            if meta['h5'] is not None:
                try:
                    meta['h5'].close()
                except Exception:
                    pass
                meta['h5'] = None


def streaming_collate_fn(batch):
    """with StreamingDataset matching collate function"""
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    return {
        'feature': features,
        'pert_idx': pert_indices,
        'group': pert_indices.float(),  # Compatible Squidiff of group Field
    }


def make_train_val_split(total_rows, seed=42, val_ratio=0.2):
    """generate train/val row index split (with the original 80/20 split Alignment)"""
    np.random.seed(seed)
    indices = np.arange(total_rows)
    np.random.shuffle(indices)
    split_idx = int((1 - val_ratio) * len(indices))
    train_subset = indices[:split_idx]
    val_subset = indices[split_idx:]
    return train_subset, val_subset


def make_stratified_split(cell_pert_names, seed=42, val_ratio=0.2, min_val=1):
    """
    Stratified sampling according to disturbance type to ensure that each disturbance is train and val There are samples in .

    Args:
        cell_pert_names: List of perturbation names for each cell, length = total_rows
        seed: random seed
        val_ratio: Validation set proportion
        min_val: Each perturbation in val The minimum number of samples to retain in
                 For the number of cells <= 1 The disturbances are all classified into train

    Returns:
        train_indices, val_indices: numpy array, global row index

    logic:
        1. Group by perturbation name
        2. Press within each group val_ratio Random split
        3. If a certain perturbation total sample <= 1: All return train
        4. If the total number of samples of a certain disturbance is small but >= 2: guarantee val at least there min_val a
        5. All disturbances occur simultaneously in train and val Medium (as long as the number of samples >= 2)
    """
    np.random.seed(seed)

    from collections import defaultdict
    pert_to_indices = defaultdict(list)
    for i, p in enumerate(cell_pert_names):
        pert_to_indices[p].append(i)

    train_indices = []
    val_indices = []

    for pert, idx_list in pert_to_indices.items():
        idx_arr = np.array(idx_list)
        n = len(idx_arr)
        np.random.shuffle(idx_arr)

        if n <= 1:
            # only 0-1 samples, all belong to train
            train_indices.extend(idx_arr.tolist())
        elif n <= 3:
            # Very few samples:1 personal return val, the rest goes to train
            val_indices.append(idx_arr[0])
            train_indices.extend(idx_arr[1:].tolist())
        else:
            # Normal layer split
            n_val = max(min_val, int(round(n * val_ratio)))
            # ensure train at least there 1 a
            n_val = min(n_val, n - 1)
            val_indices.extend(idx_arr[:n_val].tolist())
            train_indices.extend(idx_arr[n_val:].tolist())

    train_indices = np.array(train_indices, dtype=np.int64)
    val_indices = np.array(val_indices, dtype=np.int64)

    # Shuffle the order ( DataLoader Will meet again shuffle, but here it is also disrupted once to ensure uniformity)
    np.random.shuffle(train_indices)
    np.random.shuffle(val_indices)

    return train_indices, val_indices


def create_streaming_dataloader(file_paths, batch_size=128, val_ratio=0.2, seed=42, transform_fn=None):
    """
    One-stop creation streaming DataLoader.
    
    Return:
        train_loader, val_loader, unique_pert_names, pert_to_idx, num_genes, train_cell_pert_names, val_cell_pert_names
        
        - unique_pert_names: List of all unique perturbation names
        - train_cell_pert_names: List of perturbation names per cell in the training set (for evaluation)
        - val_cell_pert_names: Validation set per-cell perturbation name list (for evaluation)
    
    Args:
        file_paths: Data file path list
        batch_size: batch size
        val_ratio: Validation set proportion
        seed: random seed
        transform_fn: Optional, perform post-processing on each row of features (such as logarithmic normalization)
    """
    file_meta, common_genes, unique_pert_names, total_rows = load_metadata_from_files(file_paths)
    pert_to_idx = {name: idx for idx, name in enumerate(unique_pert_names)}
    num_genes = len(common_genes)
    
    # Build global row index + List of perturbation names by cell
    global_row_map = []
    cell_pert_names = []  # The perturbation name corresponding to each cell (corresponding to global_row_map One-to-one correspondence)
    for fi, meta in enumerate(file_meta):
        for ri in range(meta['n_rows']):
            global_row_map.append((fi, ri))
            if meta['gene_names'] is not None:
                cell_pert_names.append(str(meta['gene_names'][ri]))
            else:
                cell_pert_names.append('unknown')
    
    # train/val split(stratified sampling according to disturbance type to ensure that each disturbance is train and val There are samples in )
    train_indices, val_indices = make_stratified_split(cell_pert_names, seed, val_ratio)
    
    train_subset = [global_row_map[i] for i in train_indices]
    val_subset = [global_row_map[i] for i in val_indices]
    train_cell_pert_names = [cell_pert_names[i] for i in train_indices]
    val_cell_pert_names = [cell_pert_names[i] for i in val_indices]
    
    train_dataset = StreamingDataset(file_meta, common_genes, pert_to_idx, row_subset=train_subset, transform_fn=transform_fn)
    val_dataset = StreamingDataset(file_meta, common_genes, pert_to_idx, row_subset=val_subset, transform_fn=transform_fn)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=streaming_collate_fn, num_workers=0, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=streaming_collate_fn, num_workers=0, pin_memory=True
    )
    
    print(f"training set: {len(train_dataset)} samples | Validation set: {len(val_dataset)} samples")
    
    return train_loader, val_loader, unique_pert_names, pert_to_idx, num_genes, train_cell_pert_names, val_cell_pert_names


# =========================================================
# Compatible with original PerturbDataset Interface wrapper function
# For new models, you can directly use the above create_streaming_dataloader,
# Gradual replacement of existing models load + concat + PerturbDataset call
# =========================================================

def replace_data_loading_for_main(old_load_block, file_paths, batch_size=128):
    """
    Helper function description that replaces the data loading code.
    
    Original code:
        adatas = []
        for fp in file_paths:
            ad = anndata.read_h5ad(fp)
            adatas.append(ad)
        adata = adatas[0]
        for ad in adatas[1:]:
            adata = anndata.concat([adata, ad], join='inner')
        adata.obs['gene'] = adata.obs['gene'].astype(str)
        pert_names = np.array(adata.obs['gene'].unique().tolist())
        pert_names_list = adata.obs['gene'].astype(str).tolist()
        pert_to_idx = {name: idx for idx, name in enumerate(pert_names)}
        num_genes = adata.n_vars
        train_indices = ...; val_indices = ...
        train_adata = adata[train_indices].copy()
        val_adata = adata[val_indices].copy()
        dataset = PerturbDataset(train_adata, train_pert_names_list, pert_to_idx)
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True, collate_fn=collate_fn)
    
    New code (equivalent streaming version):
        train_loader, val_loader, pert_names_list, pert_to_idx, num_genes = \
            create_streaming_dataloader(file_paths, batch_size=128)
    """
    return create_streaming_dataloader(file_paths, batch_size)


# =========================================================
# Streaming evaluation helper function (also reads adata All data in the file, but read row by row on demand)
# =========================================================

class StreamingEvalDataset(Dataset):
    """Streaming dataset for evaluation: provides random sampling capabilities"""
    
    def __init__(self, file_meta, common_genes, pert_to_idx, row_subset):
        self.file_meta = file_meta
        self.common_genes = common_genes
        self.n_genes = len(common_genes)
        self.pert_to_idx = pert_to_idx
        self._row_map = row_subset
        self._X_cache = None  # lazy cache for evaluation
    
    def __len__(self):
        return len(self._row_map)
    
    def get_full_matrix(self):
        """return complete numpy matrix (n_samples, n_genes) — For evaluation only"""
        if self._X_cache is None:
            # Read by file group to reduce disk randomnessIO
            file_groups = {}
            pert_groups = {}
            for fi, ri in self._row_map:
                file_groups.setdefault(fi, []).append(ri)
                meta = self.file_meta[fi]
                if meta['gene_names'] is not None:
                    pert_name = str(meta['gene_names'][ri])
                else:
                    pert_name = 'unknown'
                pert_groups.setdefault(fi, []).append(pert_name)
            
            n_total = len(self._row_map)
            self._X_cache = np.zeros((n_total, self.n_genes), dtype=np.float32)
            self._pert_names = [None] * n_total
            self._pert_indices = np.zeros(n_total, dtype=np.int64)
            
            offset = 0
            for fi in sorted(file_groups.keys()):
                meta = self.file_meta[fi]
                row_indices = file_groups[fi]
                pert_names_local = pert_groups[fi]
                n = len(row_indices)
                
                h5 = meta['h5']
                if h5 is None or not h5.id:
                    h5 = _open_h5(meta['path'])
                    meta['h5'] = h5
                
                common_indices = meta['common_gene_indices']
                full_rows = stream_read_batch(h5, row_indices, meta['n_genes'])
                self._X_cache[offset:offset+n] = full_rows[:, common_indices]
                
                for j, pn in enumerate(pert_names_local):
                    self._pert_names[offset+j] = pn
                    self._pert_indices[offset+j] = self.pert_to_idx.get(pn, 0)
                
                offset += n
        
        return self._X_cache, self._pert_names, self._pert_indices
    
    def __getitem__(self, idx):
        fi, ri = self._row_map[idx]
        meta = self.file_meta[fi]
        h5 = meta['h5']
        if h5 is None or not h5.id:
            h5 = _open_h5(meta['path'])
            meta['h5'] = h5
        
        common_indices = meta['common_gene_indices']
        full_row = stream_read_row(h5, ri, meta['n_genes'])
        feature = full_row[common_indices]
        
        if meta['gene_names'] is not None:
            pert_name = str(meta['gene_names'][ri])
        else:
            pert_name = 'unknown'
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        
        return {
            'feature': torch.tensor(feature, dtype=torch.float32),
            'pert_idx': pert_idx,
        }
    
    def sample(self, n_samples):
        """sampling n_samples Indexes and characteristics of cells used to evaluate"""
        if n_samples > len(self._row_map):
            n_samples = len(self._row_map)
        sample_indices = np.random.choice(len(self._row_map), n_samples, replace=False)
        return sample_indices
    
    def close(self):
        for meta in self.file_meta:
            if meta['h5'] is not None:
                try:
                    meta['h5'].close()
                except Exception:
                    pass
                meta['h5'] = None


# =========================================================
# StreamingAnnData: Simulation AnnData interface for evaluate_model use
# =========================================================

class _StreamingArray:
    """Simulation numpy Array interface, on demand from h5py read line"""

    def __init__(self, file_meta, common_genes, row_map, transform_fn=None):
        self._file_meta = file_meta
        self._row_map = row_map
        self._common_genes = common_genes
        self._n_genes = len(common_genes)
        self.shape = (len(row_map), self._n_genes)
        self.dtype = np.float32
        self._transform_fn = transform_fn

    def _open(self, fi):
        meta = self._file_meta[fi]
        if meta['h5'] is None or not meta['h5'].id:
            meta['h5'] = _open_h5(meta['path'])
        return meta['h5']

    def _read_row(self, global_idx):
        """Read a single line and apply transform"""
        fi, ri = self._row_map[global_idx]
        meta = self._file_meta[fi]
        h5 = self._open(fi)
        full = stream_read_row(h5, ri, meta['n_genes'])
        row = full[meta['common_gene_indices']]
        if self._transform_fn is not None:
            row = self._transform_fn(row)
        return row

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self._read_row(key)
        elif isinstance(key, np.ndarray):
            result = np.zeros((len(key), self._n_genes), dtype=np.float32)
            for out_idx, global_idx in enumerate(key):
                result[out_idx] = self._read_row(global_idx)
            return result
        elif isinstance(key, slice):
            indices = range(*key.indices(len(self._row_map)))
            return self.__getitem__(np.array(list(indices)))
        else:
            return self.__getitem__(np.array(list(key)))

    def __len__(self):
        return len(self._row_map)

    def toarray(self):
        return self

    def compute_mean(self, batch_size=10000):
        """Streaming calculation of the mean of all rows (read in batches to avoid memory overflow)"""
        n = len(self._row_map)
        mean = np.zeros(self._n_genes, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            indices = np.arange(start, end)
            batch = self[indices]
            mean += batch.sum(axis=0)
        mean /= n
        return mean.astype(np.float32)


class StreamingAnnData:
    """lightweight AnnData Compatible packaging: available evaluate_model direct replacement"""

    def __init__(self, file_meta, common_genes, row_map, pert_names_list, transform_fn=None):
        self.n_obs = len(row_map)
        self.n_vars = len(common_genes)
        self.shape = (self.n_obs, self.n_vars)
        self.X = _StreamingArray(file_meta, common_genes, row_map, transform_fn)
        self._pert_names_list = pert_names_list
        self._file_meta = file_meta
        self._transform_fn = transform_fn
        self._row_map = row_map  # save row_map For use by the evaluation function (to determine the source of the sample)

    def __len__(self):
        return self.n_obs

    def load_sample_data(self, sample_indices):
        """Only read data from the specified index numpy In the array (for evaluation, the full amount of data will not be loaded)"""
        return self.X[sample_indices]

    def compute_control_mean(self, batch_size=10000):
        """Streaming computing control_mean(used in evaluation Diragr and AUPRC)"""
        return self.X.compute_mean(batch_size)

    def close(self):
        for meta in self._file_meta:
            if meta['h5'] is not None:
                try:
                    meta['h5'].close()
                except Exception:
                    pass
                meta['h5'] = None


def create_streaming_anndata(dataset, pert_names_list, transform_fn=None):
    """from StreamingDataset create StreamingAnnData(for evaluation)"""
    return StreamingAnnData(
        dataset.file_meta,
        dataset.common_genes,
        dataset._row_map,
        pert_names_list,
        transform_fn=transform_fn
    )
