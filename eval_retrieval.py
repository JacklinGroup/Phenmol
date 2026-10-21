import os
import sys
import argparse
import yaml
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from models.main_model import MicroMoleculeAligner
from data.dataset import MicroMoleculeDataset
from finetune_prediction import build_collate_fn

def compute_embeddings(model, dataloader, device):
    """
    Extract image and molecular embeddings from a data loader in evaluation mode.
    """
    model.eval()
    image_feats = []
    mol_feats = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding image and molecular features"):
            images = batch['image'].to(device)

            if batch.get('input_ids') is not None:
                i_feat, m_feat, *_ = model(
                    images=images,
                    input_ids=batch['input_ids'].to(device),
                    attention_mask=batch['attention_mask'].to(device)
                )
            elif batch.get('fingerprint') is not None:
                i_feat, m_feat, *_ = model(
                    images=images,
                    fingerprints=batch['fingerprint'].to(device)
                )
            else:
                raise ValueError("Neither input_ids nor fingerprint features were provided")

            image_feats.append(i_feat.cpu())
            mol_feats.append(m_feat.cpu())

    image_feats = torch.cat(image_feats, dim=0)
    mol_feats = torch.cat(mol_feats, dim=0)

    image_feats = F.normalize(image_feats, dim=-1)
    mol_feats = F.normalize(mol_feats, dim=-1)

    return image_feats, mol_feats

def calculate_recall(image_feats, mol_feats):
    """
    Compute bidirectional retrieval metrics.
    """
    print(f"Computing a {image_feats.size(0)}x{mol_feats.size(0)} cross-modal similarity matrix...")
    sim_matrix = image_feats @ mol_feats.t()

    num_samples = sim_matrix.size(0)
    metrics = {}

    _, i2m_ranks = sim_matrix.topk(10, dim=1)
    targets = torch.arange(num_samples).unsqueeze(1).expand_as(i2m_ranks)
    i2m_matches = (i2m_ranks == targets)

    metrics["I2M_R@1"] = i2m_matches[:, 0].float().mean().item()
    metrics["I2M_R@5"] = i2m_matches[:, :5].float().sum(dim=1).clamp(max=1.0).mean().item()
    metrics["I2M_R@10"] = i2m_matches[:, :10].float().sum(dim=1).clamp(max=1.0).mean().item()
    print(f"[Image-to-Molecule] R@1: {metrics['I2M_R@1']:.4f} | R@5: {metrics['I2M_R@5']:.4f} | R@10: {metrics['I2M_R@10']:.4f}")

    _, m2i_ranks = sim_matrix.t().topk(10, dim=1)
    m2i_matches = (m2i_ranks == targets)

    metrics["M2I_R@1"] = m2i_matches[:, 0].float().mean().item()
    metrics["M2I_R@5"] = m2i_matches[:, :5].float().sum(dim=1).clamp(max=1.0).mean().item()
    metrics["M2I_R@10"] = m2i_matches[:, :10].float().sum(dim=1).clamp(max=1.0).mean().item()
    print(f"[Molecule-to-Image] R@1: {metrics['M2I_R@1']:.4f} | R@5: {metrics['M2I_R@5']:.4f} | R@10: {metrics['M2I_R@10']:.4f}")

    # ========= MRR (Mean Reciprocal Rank) =========
    i2m_sorted = torch.argsort(sim_matrix, dim=1, descending=True)
    i2m_rank_pos = (i2m_sorted == torch.arange(num_samples).unsqueeze(1)).nonzero(as_tuple=False)[:, 1] + 1
    metrics["I2M_MRR"] = (1.0 / i2m_rank_pos.float()).mean().item()

    m2i_sorted = torch.argsort(sim_matrix.t(), dim=1, descending=True)
    m2i_rank_pos = (m2i_sorted == torch.arange(num_samples).unsqueeze(1)).nonzero(as_tuple=False)[:, 1] + 1
    metrics["M2I_MRR"] = (1.0 / m2i_rank_pos.float()).mean().item()

    metrics["Mean_MRR"] = (metrics["I2M_MRR"] + metrics["M2I_MRR"]) / 2
    print(f"[MRR] I2M: {metrics['I2M_MRR']:.4f} | M2I: {metrics['M2I_MRR']:.4f} | Mean: {metrics['Mean_MRR']:.4f}")

    mean_r1 = (metrics["I2M_R@1"] + metrics["M2I_R@1"]) / 2
    metrics["Mean_R@1"] = mean_r1
    print(f"\n> Mean retrieval R@1: {mean_r1:.4f}")

    # ========= Random baseline =========
    random_r1 = 1.0 / num_samples
    random_r5 = min(5.0 / num_samples, 1.0)
    random_r10 = min(10.0 / num_samples, 1.0)
    harmonic_num = np.sum(1.0 / np.arange(1, num_samples + 1))
    random_mrr = harmonic_num / num_samples

    print("\n> Random baseline (single-positive ranking expectation):")
    print(f"[Random] R@1: {random_r1:.4f} | R@5: {random_r5:.4f} | R@10: {random_r10:.4f} | MRR: {random_mrr:.4f}")

    metrics["Random_R@1"] = random_r1
    metrics["Random_R@5"] = random_r5
    metrics["Random_R@10"] = random_r10
    metrics["Random_MRR"] = random_mrr

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Stage 3: cross-modal retrieval evaluation")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_path = os.path.join(script_dir, 'configs', 'fusion_config.yaml')

    parser.add_argument('--config', type=str, default=default_config_path, help="Path to the YAML configuration file")
    parser.add_argument('--pretrained_ckpt', type=str, required=True, help="Path to the pretrained checkpoint")
    parser.add_argument('--split_seed', type=int, default=42, help="Split seed; keep consistent with pretraining")
    parser.add_argument('--dataset_split', type=float, default=0.8, help="Training-set fraction")
    parser.add_argument(
        '--split_strategy',
        type=str,
        default='random',
        choices=['random', 'scaffold'],
        help='Fallback split strategy when saved split indices are unavailable'
    )
    parser.add_argument(
        '--split_indices_path',
        type=str,
        default=None,
        help='Optional path to split_indices.pt; defaults to the checkpoint directory'
    )
    parser.add_argument('--batch_size', type=int, default=64, help="Evaluation batch size")
    parser.add_argument('--num_samples', type=int, default=None, help="Optional random subset size for memory-constrained evaluation")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("==================================================================")
    print("      Phenmol Stage 3 - Cross-Modal Retrieval      ")
    print("==================================================================")

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    config['config_path'] = args.config

    mol_cfg = config['model'].get('molecule_encoder', {})
    use_smiles = mol_cfg.get('type', 'fingerprint_mlp') == 'smiles'

    tokenizer = None
    if use_smiles:
        from transformers import AutoTokenizer
        tokenizer_name = mol_cfg.get('smiles_model_name', 'seyonec/ChemBERTa-zinc-base-v1')
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        mol_cfg['smiles_vocab_size'] = tokenizer.vocab_size
        if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id
        mol_cfg['pad_token_id'] = tokenizer.pad_token_id

    full_dataset = MicroMoleculeDataset(
        image_feature_path=config['data']['image_feature_path'],
        molecule_path=config['data']['molecule_path'],
        assays_path="data/assays.csv",
        return_smiles=use_smiles
    )

    if 'model' not in config:
        config['model'] = {}
    if 'vision_encoder' not in config['model']:
        config['model']['vision_encoder'] = {}
    config['model']['vision_encoder']['input_dim'] = int(full_dataset.all_img_features.shape[1])

    train_ratio = args.dataset_split
    val_ratio = 0.1
    test_ratio = 1.0 - train_ratio - val_ratio

    split_indices_path = args.split_indices_path
    if split_indices_path is None:
        ckpt_dir = os.path.dirname(args.pretrained_ckpt)
        split_indices_path = os.path.join(ckpt_dir, 'split_indices.pt')

    test_indices = None
    if os.path.exists(split_indices_path):
        split_payload = torch.load(split_indices_path, map_location='cpu')
        test_indices = split_payload.get('test_indices')
        saved_strategy = split_payload.get('split_strategy', 'unknown')
        saved_seed = split_payload.get('split_seed', 'unknown')
        print(
            f">>> Loaded saved split indices: {split_indices_path} "
            f"(strategy={saved_strategy}, seed={saved_seed})"
        )
    else:
        print(f">>> Split index file not found: {split_indices_path}")
        print(f">>> Falling back to split strategy: {args.split_strategy} (seed={args.split_seed})")

    if test_indices is None:
        if args.split_strategy == 'random':
            total_len = len(full_dataset)
            train_size = int(train_ratio * total_len)
            val_size = int(val_ratio * total_len)
            test_size = total_len - train_size - val_size
            g = torch.Generator().manual_seed(args.split_seed)
            perm = torch.randperm(total_len, generator=g).tolist()
            test_indices = perm[train_size + val_size:]
        else:
            scaffold_ids = full_dataset.meta_scaf
            unique_scaffolds = list(set(scaffold_ids))
            unique_scaffolds.sort()

            import random
            rng = random.Random(args.split_seed)
            rng.shuffle(unique_scaffolds)

            scaf_total = len(unique_scaffolds)
            scaf_train_size = int(scaf_total * train_ratio)
            scaf_val_size = int(scaf_total * val_ratio)

            train_scaffolds = set(unique_scaffolds[:scaf_train_size])
            val_scaffolds = set(unique_scaffolds[scaf_train_size:scaf_train_size + scaf_val_size])
            test_scaffolds = set(unique_scaffolds[scaf_train_size + scaf_val_size:])

            test_indices = [
                idx for idx, scaf_id in enumerate(scaffold_ids)
                if (scaf_id not in train_scaffolds) and (scaf_id not in val_scaffolds) and (scaf_id in test_scaffolds)
            ]

    print(f">>> Building the held-out retrieval test set ({len(test_indices)} samples)...")
    from torch.utils.data import Subset
    test_ds_fixed = Subset(full_dataset, test_indices)

    collate_fn = build_collate_fn(tokenizer=tokenizer, max_length=mol_cfg.get('smiles_max_length', 256), use_smiles=use_smiles)

    test_loader = DataLoader(test_ds_fixed, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn)

    print(f"\n>>> Initializing the model and loading checkpoint {args.pretrained_ckpt}")
    if 'prediction' not in config['model']:
        config['model']['prediction'] = {}
    config['model']['prediction']['num_classes'] = full_dataset.num_tasks

    model = MicroMoleculeAligner(config).to(device)

    try:
        checkpoint = torch.load(args.pretrained_ckpt, map_location=device)

        model_state_dict = model.state_dict()
        for k in list(checkpoint.keys()):
            if k in model_state_dict and checkpoint[k].shape != model_state_dict[k].shape:
                checkpoint.pop(k)

        msg = model.load_state_dict(checkpoint, strict=False)
        print(f"Checkpoint loaded. Missing or unexpected task-specific parameters:")
        print(f" - Missing keys: {msg.missing_keys}")
    except Exception as e:
        print(f"[Error] Failed to load the model checkpoint: {e}")
        exit(1)

    print("\n>>> Extracting image and molecular embeddings...")
    image_feats, mol_feats = compute_embeddings(model, test_loader, device)

    if args.num_samples is not None and args.num_samples < image_feats.size(0):
        print(f"    - Sampling {args.num_samples} examples from {image_feats.size(0)} total examples.")
        g_cpu = torch.Generator()
        g_cpu.manual_seed(args.split_seed)
        indices = torch.randperm(image_feats.size(0), generator=g_cpu)[:args.num_samples]
        image_feats = image_feats[indices]
        mol_feats = mol_feats[indices]

    calculate_recall(image_feats, mol_feats)

if __name__ == '__main__':
    main()
