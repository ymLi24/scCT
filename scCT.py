"""Train scCT on a prepared reference or map cells with a frozen run."""
import argparse
import os
from pathlib import Path


DATASETS = ("Breast", "Pancreas", "PBMC", "Liver")


def train_reference(args):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from ALAD import encode_reference, fit_reference, prepare_reference
    from map_query import write_latent

    ref = ad.read_h5ad(args.ref)
    for key in (args.label_key, args.batch_key):
        if key not in ref.obs or ref.obs[key].isna().any():
            raise ValueError(f"Reference obs must contain the complete column {key!r}.")
    if args.features:
        genes = pd.read_csv(args.features, index_col=0, dtype=str).iloc[:, 0].tolist()
    else:
        genes = ref.var_names.tolist()
        if len(genes) > 2000:
            raise ValueError("Provide --features or subset the reference to at most 2,000 genes.")
    if not ref.var_names.is_unique:
        raise ValueError("Reference gene names must be unique.")
    unknown = set(genes) - set(ref.var_names)
    if unknown:
        raise ValueError(f"Model genes are missing in the reference: {sorted(unknown)[:5]}.")
    if args.features:
        ref = ref[:, genes].copy()
    values = ref.X.data if sparse.issparse(ref.X) else ref.X
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, nonnegative prepared reference expression.")
    reference_obs = ref.obs.copy()
    label, batch = ref.obs[args.label_key].astype(str), ref.obs[args.batch_key].astype(str)
    ref.obs["sample_ID"], ref.obs["cell_type"] = batch, label
    args.out.mkdir(parents=True, exist_ok=False)
    config, device, loader, labels, _ = prepare_reference(
        ref, genes, args.out, epochs=args.epochs, batch_size=args.batch_size,
        seed=args.seed, device=args.device,
    )
    trainer = fit_reference(config, device, loader)
    latent = encode_reference(trainer, loader, reference_obs, labels)
    del trainer, loader
    write_latent(latent, args.out / "reference_latent.h5ad")


def map_query(args):
    import torch
    from map_query import encode, write_latent

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    latent = encode(args.run, args.query, device, args.allow_missing_genes)
    write_latent(latent, args.out)


def build_full_latent(train_latent_path, query_latent_path,
                      train_label_path, query_label_path):
    from visualization import visualization_full

    full_latent_adata = visualization_full(
        train_latent_path, query_latent_path,
        train_label_path, query_label_path
    )
    full_latent_adata.obs.index = (
        full_latent_adata.obs.index.str.replace(r'-\d+$', '', regex=True)
    )
    return full_latent_adata

def save_umap_panels(adata, colors, save_path, fname, ncols=2):
    import scanpy as sc
    from matplotlib import pyplot as plt

    sc.pl.umap(adata, color=colors, frameon=False,
               wspace=0.6, ncols=ncols, show=False, save=None)
    plt.savefig(os.path.join(save_path, fname), bbox_inches="tight")
    plt.close()

def apply_obs_mapping(adata, mapping: dict, cell_type_from: str = None):

    for target_col, source_col in mapping.items():
        adata.obs[target_col] = adata.obs[source_col].astype(str)
    if cell_type_from is not None:
        adata.obs['cell_type'] = adata.obs[cell_type_from].astype(str)
    return adata


def run_dataset(args):
    import pandas as pd
    import scanpy as sc
    from ALAD import process_and_save_umap_results

    name = args.dataset
    prefix = f"{name}2"
    data_root = args.data_root or Path(prefix)
    cases = pd.read_csv(data_root / f"{prefix}_delete_celltype_list.csv", index_col=0).iloc[:, 0]
    batch_key, label_key = {
        "Pancreas": ("donor", "cell_subtype"),
        "Liver": ("sample_ID", "level2"),
    }.get(name, ("sample_id", "cell_type"))

    for cell_type in cases:
        case = data_root / f"{prefix}_delete_{cell_type}"
        output = case / "resultBreast"
        result = output / "result"
        result.mkdir(parents=True, exist_ok=True)
        ref, query = (sc.read(case / file) for file in ("source_adata.h5ad", "query_adata.h5ad"))
        for data in (ref, query):
            apply_obs_mapping(data, {"sample_ID": batch_key, "level2": label_key}, label_key)
        process_and_save_umap_results(ref, query, case / "train_features.csv", output, device=args.device)

        full_latent = build_full_latent(
            output / "train_latent_z.csv", output / "query_latent_z.csv",
            case / "train_label.csv", case / "test_label.csv",
        )
        full_latent.write_h5ad(output / "full_latent_adata.h5ad")
        save_umap_panels(
            full_latent, colors=["id", "deviated_state_ref", "cell_type"],
            save_path=result, fname="umap_full_data_z.pdf",
        )


def main():
    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train on a prepared reference H5AD")
    train.add_argument("--ref", required=True, type=Path)
    train.add_argument("--out", required=True, type=Path)
    train.add_argument("--label-key", default="cell_type")
    train.add_argument("--batch-key", default="sample_id")
    train.add_argument("--features", type=Path, help="Optional train_features.csv from the reference")
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--seed", type=int)
    train.set_defaults(action=train_reference)

    mapping = commands.add_parser("map", help="Encode an unlabeled query without fine-tuning")
    mapping.add_argument("--run", required=True, type=Path)
    mapping.add_argument("--query", required=True, type=Path)
    mapping.add_argument("--out", required=True, type=Path)
    mapping.add_argument("--allow-missing-genes", action="store_true")
    mapping.set_defaults(action=map_query)
    example = commands.add_parser("example", help="Run a prepared example dataset")
    example.add_argument("--dataset", default="Breast", choices=DATASETS)
    example.add_argument("--data-root", type=Path, help="Directory containing the example dataset")
    example.set_defaults(action=run_dataset)
    for command in (train, mapping, example):
        command.add_argument("--device", help="cpu, cuda, or cuda:<index> (default: auto)")

    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
