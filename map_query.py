"""Encode prepared cells with a frozen scCT checkpoint."""
import json

import anndata as ad
import numpy as np
from scipy import sparse
import torch

from model import CellClassifier, Encoder


def encode(run, input_path, device_name, allow_missing_genes=False):
    record = json.loads((run / "training_args.json").read_text(encoding="utf-8"))
    args = record["args"]
    if record["completed_epochs"] != args["num_epochs"]:
        raise ValueError("The scCT training run is incomplete.")
    genes = json.loads((run / "highly_variable_genes.json").read_text(encoding="utf-8"))
    labels = json.loads((run / "label_mapping.json").read_text(encoding="utf-8"))
    device = torch.device(device_name)
    encoder = Encoder(args["latent_dim"], args["dim"], args["spec_norm"])
    head = CellClassifier(args["latent_dim"], args["num_celltypes"])
    checkpoint = torch.load(run / "weights/model_parameters.pth", map_location="cpu")
    encoder.load_state_dict(checkpoint["Encoder"])
    head.load_state_dict(checkpoint["cellClassifier"])
    encoder.to(device).eval()
    head.to(device).eval()
    del checkpoint

    data = ad.read_h5ad(input_path, backed="r")
    try:
        if data.n_obs == 0 or not data.obs_names.is_unique or not data.var_names.is_unique:
            raise ValueError("Expected a nonempty input with unique cell IDs and genes.")
        indices = data.var_names.get_indexer(genes)
        present = indices >= 0
        missing = [gene for gene, found in zip(genes, present) if not found]
        if not present.any() or (missing and not allow_missing_genes):
            raise ValueError(f"Missing {len(missing)} of {len(genes)} model genes (e.g. {missing[:5]}).")
        z = np.empty((data.n_obs, args["latent_dim"]), dtype=np.float32)
        pred = np.empty(data.n_obs, dtype=np.int64)
        confidence = np.empty(data.n_obs, dtype=np.float32)
        batch_size = args["batch_size"]
        with torch.no_grad():
            for start in range(0, data.n_obs, batch_size):
                stop = min(start + batch_size, data.n_obs)
                block = data.X[start:stop, :][:, indices[present]]
                block = block.toarray() if sparse.issparse(block) else block
                x = np.asarray(block, dtype=np.float32)
                if not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError("Expected finite, nonnegative prepared expression values.")
                if missing:
                    x = np.zeros((stop - start, len(genes)), dtype=np.float32)
                    x[:, present] = block
                latent = encoder(torch.from_numpy(np.ascontiguousarray(x)).to(device))
                probability, cell_type = head(latent).softmax(dim=1).max(dim=1)
                z[start:stop] = latent.cpu().numpy()
                pred[start:stop] = cell_type.cpu().numpy()
                confidence[start:stop] = probability.cpu().numpy()
        result = ad.AnnData(z, obs=data.obs.copy())
    finally:
        data.file.close()
    if not np.isfinite(z).all() or not np.isfinite(confidence).all():
        raise FloatingPointError("Nonfinite scCT output.")
    result.obs["scCT_pred_cell_type"] = [labels[str(index)] for index in pred]
    result.obs["scCT_pred_probability"] = confidence
    result.uns["missing_model_genes"] = missing
    return result


def write_latent(result, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output)
