import csv
import json
import os
from pathlib import Path
import random

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from local_geometry import set_local_geometry_defaults
from train import ALADTrainer
from preprocess import get_new_adata_dataloader, get_resample_combined_single_cell_dataloader


class Args:
    """Parameters for reference training and frozen query mapping."""

    def __init__(self, adata, genes, *, epochs=None, batch_size=None, seed=None):
        self.num_epochs = 300 if epochs is None else epochs
        self.lr = 1e-4
        self.latent_dim = 50
        self.seed = 42 if seed is None else seed
        if batch_size is None:
            batch_size = 512 if adata.n_obs < 20000 else 4096
        self.batch_size = batch_size
        self.pretrained = False
        self.spec_norm = True
        self.dim = len(genes)
        self.num_batches = adata.obs["sample_ID"].nunique()
        self.num_celltypes = adata.obs["cell_type"].nunique()

        # Training objective
        self.lambda_adv = 1.0
        self.lambda_cycle = 0.5
        self.lambda_batch = 0.4
        self.lambda_cell = 0.4
        self.warmup_epochs = 30
        self.ramp_epochs = 60

        # Local geometry in the reference
        self.lambda_local = 0.2
        self.local_warmup = 10
        self.local_ramp = 10
        set_local_geometry_defaults(self)


def prepare_reference(adata, genes, output, *, epochs=None, batch_size=None, seed=None, device=None):
    args = Args(adata, genes, epochs=epochs, batch_size=batch_size, seed=seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args.output_dir = Path(output)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    adata.var["highly_variable"] = adata.var_names.isin(genes)
    groups = adata.obs.groupby("sample_ID", observed=True).indices
    loader, labels, ordered_genes = get_resample_combined_single_cell_dataloader(
        [adata[indices].copy() for indices in groups.values()],
        args, label_column="cell_type", resampling_strategy="none",
    )
    write_json(args.output_dir / "highly_variable_genes.json", ordered_genes)
    write_json(args.output_dir / "label_mapping.json", labels)
    return args, device, loader, labels, ordered_genes


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fit_reference(args, device, loader):
    trainer = ALADTrainer(args, loader, device)
    history = trainer.train()
    if any(len(series) != args.num_epochs for series in history.values()):
        raise RuntimeError("Incomplete training history.")
    if not np.isfinite(pd.DataFrame(history).to_numpy()).all():
        raise FloatingPointError("Training history contains a nonfinite loss.")
    config = {key: value for key, value in vars(args).items() if key != "output_dir"}
    write_json(args.output_dir / "training_args.json",
               {"args": config, "completed_epochs": args.num_epochs})
    return trainer


def encode_reference(trainer, loader, obs, labels):
    """Encode the fitted reference and place predictions in input cell order."""
    trainer.E.eval()
    trainer.cellClassifier.eval()
    latent = np.empty((len(obs), trainer.args.latent_dim), dtype=np.float32)
    predicted = np.empty(len(obs), dtype=np.int64)
    probability = np.empty(len(obs), dtype=np.float32)
    seen = np.zeros(len(obs), dtype=bool)
    path = trainer.args.output_dir / "reference_inference_batches.csv"
    with path.open("x", encoding="utf-8", newline="") as f, torch.no_grad():
        writer = csv.writer(f)
        writer.writerow(("batch", "cell_id"))
        for batch, (x, _, _, ids) in enumerate(loader):
            rows = obs.index.get_indexer(ids)
            if (rows < 0).any() or seen[rows].any() or len(set(ids)) != len(ids):
                raise ValueError("Reference inference returned unknown or duplicate cell IDs.")
            z = trainer.E(x.to(trainer.device))
            p, label = trainer.cellClassifier(z).softmax(dim=1).max(dim=1)
            latent[rows] = z.cpu().numpy()
            predicted[rows] = label.cpu().numpy()
            probability[rows] = p.cpu().numpy()
            seen[rows] = True
            writer.writerows((batch, cell_id) for cell_id in ids)
    if not seen.all() or not np.isfinite(latent).all() or not np.isfinite(probability).all():
        raise ValueError("Reference inference did not produce complete finite results.")
    result = ad.AnnData(latent, obs=obs.copy())
    result.obs["scCT_pred_cell_type"] = [labels[label] for label in predicted]
    result.obs["scCT_pred_probability"] = probability
    result.uns["missing_model_genes"] = []
    return result


def process_and_save_umap_results(adata, adata2, train_features_path, save_path, *, device=None):
    save_path = os.fspath(save_path)
    genes = pd.read_csv(train_features_path, index_col=0, dtype=str).iloc[:, 0].tolist()
    args, device, train_dataloader, label_mapping, highly_variable_genes = prepare_reference(
        adata, genes, save_path, device=device,
    )

    num_datasets = 32
    test_loader, updated_label_mapping = get_new_adata_dataloader(
        adata2, highly_variable_genes, label_mapping, args, num_datasets, label_column='cell_type'
    )

    with (Path(save_path) / 'label_mapping.json').open('w', encoding='utf-8') as file:
        json.dump(updated_label_mapping, file)

    alad = fit_reference(args, device, train_dataloader)


    alad.G.eval()
    alad.Dxx.eval()
    alad.E.eval()
    alad.Dxz.eval()                
    alad.BatchClassifier.eval()   
    alad.cellClassifier.eval()     

    latent_train, latent_query = [], []
    train_latent_x, query_latent_x = [], []
    train_scores, query_scores = [], []          
    train_scores_xz, query_scores_xz = [], []    
    train_scores_cell, query_scores_cell = [], []
    train_indices, query_indices = [], []
    reconstructed_labels, batch_labels = [], []

  
    train_pred_ids, query_pred_ids = [], []

    with torch.no_grad():
        # --------- train ----------
        for x, label, _, idx in train_dataloader:
            x = x.to(device)
            label = label.to(device)
            z = alad.E(x)
            x_reconstructed = alad.G(z)


            _, feature_real_xx = alad.Dxx(x, x)
            _, feature_gen_xx = alad.Dxx(x, x_reconstructed)
            score_xx = torch.sum(torch.abs(feature_real_xx - feature_gen_xx), dim=1)

            _, feature_real_xz = alad.Dxz(x, z)
            _, feature_fake_xz = alad.Dxz(x_reconstructed, z)
            score_xz = torch.sum(torch.abs(feature_real_xz - feature_fake_xz), dim=1)

            # CellClassifier 
            logits_cell = alad.cellClassifier(z)
            probs_cell = F.softmax(logits_cell, dim=1)
            p_max, _ = torch.max(probs_cell, dim=1)
            score_cell = -torch.log(p_max + 1e-12)
            pred_ids = torch.argmax(probs_cell, dim=1)

            latent_train.append(z.cpu().numpy())
            train_latent_x.append(x_reconstructed.cpu().numpy())
            train_scores.append(score_xx.cpu().numpy())
            train_scores_xz.append(score_xz.cpu().numpy())         
            train_scores_cell.append(score_cell.cpu().numpy())     
            train_indices.append(idx)
            reconstructed_labels.append(label.cpu().numpy())
            batch_labels.extend([0] * x.size(0))
   
   
            train_pred_ids.append(pred_ids.cpu().numpy())

        # --------- test ----------
        for x, label, _, idx in test_loader:
            x = x.to(device)
            label = label.to(device)
            z = alad.E(x)
            x_reconstructed = alad.G(z)

            _, feature_real_xx = alad.Dxx(x, x)
            _, feature_gen_xx = alad.Dxx(x, x_reconstructed)
            score_xx = torch.sum(torch.abs(feature_real_xx - feature_gen_xx), dim=1)

            _, feature_real_xz = alad.Dxz(x, z)
            _, feature_fake_xz = alad.Dxz(x_reconstructed, z)
            score_xz = torch.sum(torch.abs(feature_real_xz - feature_fake_xz), dim=1)

  
            logits_cell = alad.cellClassifier(z)
            probs_cell = F.softmax(logits_cell, dim=1)
            p_max, _ = torch.max(probs_cell, dim=1)
            score_cell = -torch.log(p_max + 1e-12)

            pred_ids = torch.argmax(probs_cell, dim=1)

            latent_query.append(z.cpu().numpy())
            query_latent_x.append(x_reconstructed.cpu().numpy())
            query_scores.append(score_xx.cpu().numpy())
            query_scores_xz.append(score_xz.cpu().numpy())        
            query_scores_cell.append(score_cell.cpu().numpy())    
            query_indices.append(idx)
            reconstructed_labels.append(label.cpu().numpy())
            batch_labels.extend([1] * x.size(0))

            query_pred_ids.append(pred_ids.cpu().numpy())


    latent_train = np.concatenate(latent_train, axis=0)
    latent_query = np.concatenate(latent_query, axis=0)
    # train_latent_x = np.concatenate(train_latent_x, axis=0)
    # query_latent_x = np.concatenate(query_latent_x, axis=0)
    train_indices = np.concatenate(train_indices)
    query_indices = np.concatenate(query_indices)
    train_scores = np.concatenate(train_scores, axis=0)
    query_scores = np.concatenate(query_scores, axis=0)
    train_scores_xz = np.concatenate(train_scores_xz, axis=0)         
    query_scores_xz = np.concatenate(query_scores_xz, axis=0)        
    train_scores_cell = np.concatenate(train_scores_cell, axis=0)    
    query_scores_cell = np.concatenate(query_scores_cell, axis=0)    


    train_pred_ids = np.concatenate(train_pred_ids, axis=0)
    query_pred_ids = np.concatenate(query_pred_ids, axis=0)


    save_train_latent="train_latent_x.csv"
    save_query_latent="query_latent_x.csv"
    save_train_latent_z="train_latent_z.csv"
    save_query_latent_z="query_latent_z.csv"
    save_train_score="train_scores.csv"          
    save_query_score="query_scores.csv"         
    save_train_score_xz="train_scores_xz.csv"    
    save_query_score_xz="query_scores_xz.csv"    
    save_train_score_cell="train_scores_cell.csv"
    save_query_score_cell="query_scores_cell.csv"

    pd.DataFrame(latent_train, index=train_indices).to_csv(save_path+"/"+save_train_latent_z, index=True, header=True)
    pd.DataFrame(latent_query, index=query_indices).to_csv(save_path+"/"+save_query_latent_z, index=True, header=True)
    # pd.DataFrame(train_latent_x, index=train_indices).to_csv(save_path+"/"+save_train_latent, index=True, header=True)
    # pd.DataFrame(query_latent_x, index=query_indices).to_csv(save_path+"/"+save_query_latent, index=True, header=True)
    pd.DataFrame(train_scores, index=train_indices, columns=["score"]).to_csv(save_path+"/"+save_train_score, index=True, header=True)
    pd.DataFrame(query_scores, index=query_indices, columns=["score"]).to_csv(save_path+"/"+save_query_score, index=True, header=True)


    pd.DataFrame(train_scores_xz, index=train_indices, columns=["score_xz"]).to_csv(save_path+"/"+save_train_score_xz, index=True, header=True)
    pd.DataFrame(query_scores_xz, index=query_indices, columns=["score_xz"]).to_csv(save_path+"/"+save_query_score_xz, index=True, header=True)
    pd.DataFrame(train_scores_cell, index=train_indices, columns=["score_cell"]).to_csv(save_path+"/"+save_train_score_cell, index=True, header=True)
    pd.DataFrame(query_scores_cell, index=query_indices, columns=["score_cell"]).to_csv(save_path+"/"+save_query_score_cell, index=True, header=True)


    train_id_to_name = {k: v for k, v in label_mapping.items()}
    test_id_to_name = {k: v for k, v in updated_label_mapping.items()}

    train_pred_names = np.array([train_id_to_name.get(int(i), f"UNK_{int(i)}") for i in train_pred_ids])
    query_pred_names = np.array([test_id_to_name.get(int(i), f"UNK_{int(i)}") for i in query_pred_ids])

    save_train_pred_ids = "train_pred_cell_id.csv"
    save_query_pred_ids = "query_pred_cell_id.csv"
    save_train_pred_names = "train_pred_cell_name.csv"
    save_query_pred_names = "query_pred_cell_name.csv"

    pd.DataFrame(train_pred_ids, index=train_indices, columns=["pred_cell_id"]).to_csv(save_path+"/"+save_train_pred_ids, index=True, header=True)
    pd.DataFrame(query_pred_ids, index=query_indices, columns=["pred_cell_id"]).to_csv(save_path+"/"+save_query_pred_ids, index=True, header=True)
    pd.DataFrame(train_pred_names, index=train_indices, columns=["pred_cell_name"]).to_csv(save_path+"/"+save_train_pred_names, index=True, header=True)
    pd.DataFrame(query_pred_names, index=query_indices, columns=["pred_cell_name"]).to_csv(save_path+"/"+save_query_pred_names, index=True, header=True)
