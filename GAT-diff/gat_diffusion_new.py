"""Compatibility imports for graph models sharing the released GAT diffusion code."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_spec = spec_from_file_location("_hypervk_gat", Path(__file__).with_name("GAT-diff.py"))
_gat = module_from_spec(_spec)
_spec.loader.exec_module(_gat)
GaussianDiffusion = _gat.GaussianDiffusion
ModelMeanType = _gat.ModelMeanType
ModelVarType = _gat.ModelVarType
LossType = _gat.LossType
get_named_beta_schedule = _gat.get_named_beta_schedule
timestep_embedding = _gat.timestep_embedding
mean_flat = _gat.mean_flat
