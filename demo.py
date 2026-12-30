"""Small CPU example using the HGNN-Diffusion encoder and sampler."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "HGNN-diff"))
from HGNN_diff import ImprovedHGNNDiffusionModel, create_gaussian_diffusion

OUT = ROOT / "results" / "demo"
CONDITIONS = ["non-targeting", "MED12"]
CONFIG = dict(hidden_dim=16, hidden_sizes=32, num_layers=1, dropout=0.0,
              hg_k=5, diffusion_steps=64)


def read_panel():
    panel = pd.read_csv(ROOT / "examples" / "k562_panel.csv")
    counts = panel.groupby(["split", "condition"]).size().to_dict()
    if counts != {(s, c): n for s, n in [("train", 64), ("val", 26)] for c in CONDITIONS}:
        raise ValueError("Unexpected condition labels or split sizes")
    return panel, panel.columns[2:].tolist()


def fit(train, genes, path, steps=600, seed=42):
    """Fit only on training rows. Store one training context per condition."""
    if not train["split"].eq("train").all():
        raise ValueError("Pass only the training split")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x = torch.tensor(train[genes].to_numpy(dtype=np.float32))
    labels = torch.tensor([CONDITIONS.index(c) for c in train["condition"]])
    model = ImprovedHGNNDiffusionModel(num_genes=len(genes), **CONFIG)
    diffusion = create_gaussian_diffusion(CONFIG["diffusion_steps"])
    graph = model.build_hypergraph(x, k=model.hg_k)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        context = model.aggregate_graph_context(model.hg_encoder(x, graph), labels)
        t = torch.randint(0, diffusion.num_timesteps, (len(x),))
        noise = torch.randn_like(x)
        noisy = diffusion.q_sample(x, t, noise=noise)
        estimate = model(noisy, diffusion._scale_timesteps(t), graph_context=context)
        loss = torch.nn.functional.mse_loss(estimate, noise)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (0, steps - 1):
            print(f"Step {step + 1:3d}   noise MSE {loss.item():.5f}")
    model.eval()
    with torch.no_grad():
        emb = model.hg_encoder(x, graph)
        contexts = torch.stack([emb[labels == i].mean(0) for i in range(len(CONDITIONS))])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=model.state_dict(), config=CONFIG, genes=genes,
                    conditions=CONDITIONS, contexts=contexts), path)


@torch.no_grad()
def predict(path, n=128, seed=123):
    """Generate two condition means from a checkpoint without reading validation data."""
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    genes, config = state["genes"], state["config"]
    model = ImprovedHGNNDiffusionModel(num_genes=len(genes), **config)
    model.load_state_dict(state["weights"])
    model.eval()
    diffusion = create_gaussian_diffusion(config["diffusion_steps"])
    means = {}
    for condition, context in zip(state["conditions"], state["contexts"]):
        # Pair random draws across conditions to reduce sampling noise in their difference.
        torch.manual_seed(seed)
        samples = diffusion.p_sample_loop(
            model, (n, len(genes)), device="cpu",
            model_kwargs={"graph_context": context.expand(n, -1)})
        if not torch.isfinite(samples).all():
            raise ValueError("Non-finite prediction")
        means[condition] = samples.mean(0).numpy()
    result = pd.DataFrame(means, index=pd.Index(genes, name="gene"))
    result["predicted_delta"] = result["MED12"] - result["non-targeting"]
    return result


def evaluate(prediction, validation):
    if not validation["split"].eq("val").all():
        raise ValueError("Pass only the validation split")
    means = validation.groupby("condition")[prediction.index.tolist()].mean()
    table = prediction.copy()
    table["observed_delta"] = means.loc["MED12"] - means.loc["non-targeting"]
    table["absolute_error"] = (table.predicted_delta - table.observed_delta).abs()
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Non-finite result")
    print(f"Genes {len(table)}   delta MAE {table.absolute_error.mean():.5f}")
    return table


if __name__ == "__main__":
    panel, genes = read_panel()
    checkpoint = OUT / "tiny_hgnn.pt"
    fit(panel[panel.split == "train"], genes, checkpoint)
    result = evaluate(predict(checkpoint), panel[panel.split == "val"])
    result.to_csv(OUT / "predictions.csv")
    print(result.round(4).head().to_string())
