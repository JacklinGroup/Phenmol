import os
import sys
import atexit
import torch
import torch.nn as nn
import yaml
import argparse
import json
import numpy as np
from torch.utils.data import DataLoader, random_split, Subset
from datetime import datetime

from models.main_model import MicroMoleculeAligner
from data.dataset import MicroMoleculeDataset
from utils.losses import ContrastiveLoss, MatchingLoss
from utils.logging_utils import Tee, EarlyStopper
from utils.train_utils import train_one_epoch


def infer_early_stop_mode(monitor_name):
    if monitor_name.endswith('_acc'):
        return 'max'
    return 'min'

def set_seed(seed):
    """Set all random seeds for reproducible training."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def build_collate_fn(tokenizer=None, max_length=256, use_smiles=False):
    """
    Build a collate function for multimodal mini-batches.
    It stacks image features and labels and optionally tokenizes SMILES strings.
    """
    def collate(batch):
        images = torch.stack([b['image'] for b in batch], dim=0)
        labels = torch.stack([b['label'] for b in batch], dim=0)
        fingerprints = torch.stack([b['fingerprint'] for b in batch], dim=0) if 'fingerprint' in batch[0] else None
        plate_ids = torch.tensor([b['plate_id'] for b in batch], dtype=torch.long) if 'plate_id' in batch[0] else None
        scaffold_ids = torch.tensor([b['scaffold_id'] for b in batch], dtype=torch.long) if 'scaffold_id' in batch[0] else None

        input_ids = None
        attention_mask = None
        if use_smiles and tokenizer is not None:
            smiles_list = [b['smiles'] for b in batch]
            tokenized = tokenizer(smiles_list, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
            input_ids = tokenized['input_ids']
            attention_mask = tokenized['attention_mask']

        collated = {'image': images, 'label': labels}
        if fingerprints is not None: collated['fingerprint'] = fingerprints
        if plate_ids is not None: collated['plate_id'] = plate_ids
        if scaffold_ids is not None: collated['scaffold_id'] = scaffold_ids
        if input_ids is not None: collated['input_ids'] = input_ids
        if attention_mask is not None: collated['attention_mask'] = attention_mask
        return collated
    return collate

def main():
    parser = argparse.ArgumentParser(description="Stage 1: multimodal contrastive pretraining (ITC + ITM)")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_path = os.path.join(script_dir, 'configs', 'fusion_config.yaml')

    parser.add_argument('--config', type=str, default=default_config_path, help="Path to the YAML configuration file")
    parser.add_argument('--lr', type=float, default=None, help="Override the learning rate defined in the configuration")
    parser.add_argument('--dataset_split', type=float, default=0.8, help="Training-set fraction; the remainder is divided between validation and test")
    parser.add_argument(
        '--split_strategy',
        type=str,
        default='random',
        choices=['random', 'scaffold'],
        help="Pretraining split strategy: random or scaffold (default: random)",
    )
    parser.add_argument('--split_seed', type=int, default=42, help="Split seed shared across pretraining and evaluation")
    parser.add_argument('--seed', type=int, default=0, help="Random seed for model initialization")
    parser.add_argument('--output_dir', type=str, default=None, help="Directory for logs and checkpoints")
    parser.add_argument('--w_itc', type=float, default=1.0, help="Weight of the ITC loss")
    parser.add_argument('--w_ortho', type=float, default=0.5, help="Weight of the orthogonality loss")
    parser.add_argument('--w_batch_private', type=float, default=0.2, help="Weight of private-space plate classification loss")
    parser.add_argument('--w_batch_shared', type=float, default=0.2, help="Weight of shared-space adversarial plate loss")
    parser.add_argument('--w_scf', type=float, default=0.2, help="Weight of scaffold classification loss")
    parser.add_argument(
        '--grl_alpha_schedule',
        type=str,
        default='constant',
        choices=['constant', 'linear', 'cosine'],
        help='GRL alpha schedule',
    )
    parser.add_argument('--grl_alpha_min', type=float, default=1.0, help='Minimum GRL alpha')
    parser.add_argument('--grl_alpha_max', type=float, default=1.0, help='Maximum GRL alpha')
    parser.add_argument(
        '--early_stop_monitor',
        type=str,
        default='itc_loss',
        choices=['loss', 'itc_loss', 'loss_ortho', 'loss_batch', 'loss_batch_private', 'loss_batch_shared', 'loss_scf', 'itm_loss', 'batch_private_acc', 'batch_shared_acc'],
        help='Metric monitored for early stopping (default: itc_loss)',
    )
    parser.add_argument(
        '--early_stop_mode',
        type=str,
        default='auto',
        choices=['auto', 'min', 'max'],
        help='Early-stopping mode; auto infers the direction from the metric',
    )
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    config['config_path'] = args.config

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("==================================================================")
    print("      Phenmol Stage 1 - Multimodal Pretraining      ")
    print("==================================================================")
    print(f"Device: {device}")

    if args.output_dir:
        log_root = args.output_dir
    else:
        log_root = "./log/pretrain_" + datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    os.makedirs(log_root, exist_ok=True)
    console_log_path = os.path.join(log_root, "console.log")
    console_log = open(console_log_path, "w")
    sys.stdout = Tee(sys.stdout, console_log)
    sys.stderr = Tee(sys.stderr, console_log)
    atexit.register(console_log.close)
    with open(os.path.join(log_root, "config.json"), 'w') as f:
        json.dump(config, f, indent=4)

    print(">>> Loading the multimodal dataset...")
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
    config['model']['prediction']['num_classes'] = full_dataset.num_tasks

    config['model']['num_plates'] = getattr(full_dataset, 'num_plates', 1)
    config['model']['num_scaffolds'] = getattr(full_dataset, 'num_scaffolds', 1)

    train_ratio = args.dataset_split
    val_ratio = 0.1
    test_ratio = 1.0 - train_ratio - val_ratio

    if args.split_strategy == 'random':
        total_len = len(full_dataset)
        train_size = int(train_ratio * total_len)
        val_size = int(val_ratio * total_len)
        test_size = total_len - train_size - val_size

        print(f">>> Random split (seed={args.split_seed}):")
        print(f"    Train: {train_size} | Val: {val_size} | Test: {test_size}")

        g = torch.Generator().manual_seed(args.split_seed)
        perm = torch.randperm(total_len, generator=g).tolist()
        train_indices = perm[:train_size]
        val_indices = perm[train_size:train_size + val_size]
        test_indices = perm[train_size + val_size:]

        train_ds_fixed = Subset(full_dataset, train_indices)
        val_ds_fixed = Subset(full_dataset, val_indices)
        test_ds_fixed = Subset(full_dataset, test_indices)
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

        train_indices, val_indices, test_indices = [], [], []
        for idx, scaf_id in enumerate(scaffold_ids):
            if scaf_id in train_scaffolds:
                train_indices.append(idx)
            elif scaf_id in val_scaffolds:
                val_indices.append(idx)
            else:
                test_indices.append(idx)

        print(f">>> Scaffold split (seed={args.split_seed}):")
        print(f"    Train: {len(train_indices)} | Val: {len(val_indices)} | Test: {len(test_indices)}")

        train_ds_fixed = Subset(full_dataset, train_indices)
        val_ds_fixed = Subset(full_dataset, val_indices)
        test_ds_fixed = Subset(full_dataset, test_indices)

    split_index_path = os.path.join(log_root, "split_indices.pt")
    split_payload = {
        'split_strategy': args.split_strategy,
        'split_seed': args.split_seed,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'dataset_size': len(full_dataset),
        'train_indices': train_indices,
        'val_indices': val_indices,
        'test_indices': test_indices,
    }
    torch.save(split_payload, split_index_path)
    print(f">>> Saved split indices: {split_index_path}")

    set_seed(args.seed)

    collate_fn = build_collate_fn(tokenizer=tokenizer, max_length=mol_cfg.get('smiles_max_length', 256), use_smiles=use_smiles)
    num_workers = config['data'].get('num_workers', 4)
    train_loader = DataLoader(train_ds_fixed, batch_size=config['data']['batch_size'], shuffle=True, num_workers=num_workers, collate_fn=collate_fn)

    print(">>> Initializing the multimodal backbone...")
    model = MicroMoleculeAligner(config).to(device)
    learning_rate = args.lr if args.lr is not None else float(config['train']['learning_rate'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    criterion_itc = ContrastiveLoss()
    itm_cfg = config['model'].get('itm', {'enable': True, 'loss_weight': 1.0})
    criterion_itm = MatchingLoss() if itm_cfg.get('enable', True) else None
    itm_weight = float(itm_cfg.get('loss_weight', 1.0))
    lm_weight = 0.0

    patience = config['train'].get('patience', 10)
    stop_mode = infer_early_stop_mode(args.early_stop_monitor) if args.early_stop_mode == 'auto' else args.early_stop_mode
    early_stopper = EarlyStopper(patience=patience, mode=stop_mode)
    print(f">>> Early-stopping metric: {args.early_stop_monitor} | mode: {stop_mode}")

    print(">>> Starting pretraining")
    for epoch in range(config['train']['epochs']):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion_itc,
            criterion_itm,
            itm_weight,
            device,
            epoch,
            lm_weight=lm_weight,
            w_itc=args.w_itc,
            w_ortho=args.w_ortho,
            w_batch_private=args.w_batch_private,
            w_batch_shared=args.w_batch_shared,
            w_scf=args.w_scf,
            grl_alpha_schedule=args.grl_alpha_schedule,
            grl_alpha_min=args.grl_alpha_min,
            grl_alpha_max=args.grl_alpha_max,
            total_epochs=config['train']['epochs'],
        )
        train_loss = train_stats['loss']
        print(
            f"Epoch {epoch:03d} | Pretrain Loss: {train_loss:.4f} | "
            f"itc_loss: {train_stats['itc_loss']:.4f} | "
            f"loss_ortho: {train_stats['loss_ortho']:.4f} | "
            f"loss_batch_private: {train_stats['loss_batch_private']:.4f} | "
            f"loss_batch_shared: {train_stats['loss_batch_shared']:.4f} | "
            f"loss_batch: {train_stats['loss_batch']:.4f} | "
            f"loss_scf: {train_stats['loss_scf']:.4f} | "
            f"itm_loss: {train_stats['itm_loss']:.4f} | "
            f"batch_private_acc: {train_stats['batch_private_acc']:.4f} | "
            f"batch_shared_acc: {train_stats['batch_shared_acc']:.4f} | "
            f"grl_alpha: {train_stats['grl_alpha']:.4f}"
        )

        monitor_value = train_stats[args.early_stop_monitor]
        prev_best = early_stopper.best_score
        early_stopper(monitor_value)
        if prev_best is None or early_stopper.best_score != prev_best:
            best_ckpt_path = os.path.join(log_root, "pretrain_best.pth")
            torch.save(model.state_dict(), best_ckpt_path)
            print(f">>> Saved best checkpoint: {args.early_stop_monitor} = {monitor_value:.4f}")

        if early_stopper.early_stop:
            print(f">>> Early stopping triggered (metric {args.early_stop_monitor} did not improve at epoch {epoch}).")
            break

    print(f">>> Pretraining complete. Best checkpoint: {log_root}/pretrain_best.pth")

if __name__ == '__main__':
    main()
