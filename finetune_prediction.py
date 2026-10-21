import os
import sys
import atexit
import torch
import torch.nn as nn
import yaml
import argparse
import json
import csv
import numpy as np
from torch.utils.data import DataLoader, random_split, Subset
from datetime import datetime

from models.main_model import MicroMoleculeAligner
from data.dataset import MicroMoleculeDataset
from utils.logging_utils import Tee, EarlyStopper
from utils.train_utils import train_prediction, evaluate

def set_seed(seed):
    """Set all random seeds."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def build_collate_fn(tokenizer=None, max_length=256, use_smiles=False):
    def collate(batch):
        images = torch.stack([b['image'] for b in batch], dim=0)
        labels = torch.stack([b['label'] for b in batch], dim=0)
        fingerprints = torch.stack([b['fingerprint'] for b in batch], dim=0) if 'fingerprint' in batch[0] else None

        input_ids = None
        attention_mask = None
        if use_smiles and tokenizer is not None:
            smiles_list = [b['smiles'] for b in batch]
            tokenized = tokenizer(smiles_list, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
            input_ids = tokenized['input_ids']
            attention_mask = tokenized['attention_mask']

        collated = {'image': images, 'label': labels}
        if fingerprints is not None: collated['fingerprint'] = fingerprints
        if input_ids is not None: collated['input_ids'] = input_ids
        if attention_mask is not None: collated['attention_mask'] = attention_mask
        return collated
    return collate

def main():
    parser = argparse.ArgumentParser(description="Stage 2: multi-label bioactivity prediction fine-tuning")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_path = os.path.join(script_dir, 'configs', 'fusion_config.yaml')

    parser.add_argument('--config', type=str, default=default_config_path, help="Path to the YAML configuration file")
    parser.add_argument('--pretrained_ckpt', type=str, required=True, help="Path to the pretrained checkpoint")
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 10, 20, 30, 40], help="Random seeds used for repeated evaluation")
    parser.add_argument('--lr', type=float, default=1e-4, help="Fine-tuning learning rate")
    parser.add_argument('--dataset_split', type=float, default=0.8, help="Training-set fraction; keep consistent with pretraining")
    parser.add_argument('--split_seed', type=int, default=42, help="Split seed; keep consistent with pretraining")
    parser.add_argument('--output_dir', type=str, default=None, help="Directory for logs and checkpoints")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    config['config_path'] = args.config

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("==================================================================")
    print("      Phenmol Stage 2 - Bioactivity Prediction      ")
    print("==================================================================")

    if args.output_dir:
        log_root = args.output_dir
    else:
        log_root = "./log/finetune_" + datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    os.makedirs(log_root, exist_ok=True)
    sys.stdout = Tee(sys.stdout, open(os.path.join(log_root, "console.log"), "w"))
    sys.stderr = Tee(sys.stderr, open(os.path.join(log_root, "console.err"), "w"))

    f_auc = open(os.path.join(log_root, "test_auc_summary.csv"), "w", newline='')
    f_aup = open(os.path.join(log_root, "test_aup_summary.csv"), "w", newline='')
    writer_auc = csv.writer(f_auc)
    writer_aup = csv.writer(f_aup)

    print(">>> Loading the bioactivity dataset...")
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

    num_tasks = full_dataset.num_tasks
    config['model']['prediction']['num_classes'] = num_tasks

    config['model']['num_plates'] = getattr(full_dataset, 'num_plates', 1)
    config['model']['num_scaffolds'] = getattr(full_dataset, 'num_scaffolds', 1)

    header = [f"Task_{i}" for i in range(num_tasks)] + ["mean"]
    writer_auc.writerow(header); writer_aup.writerow(header)

    labeled_indices = [
        idx for idx, (_, _, label_tensor, _) in enumerate(full_dataset.samples)
        if not torch.isnan(label_tensor).all()
    ]
    labeled_dataset = Subset(full_dataset, labeled_indices)

    print(
        f">>> Labeled samples retained: {len(labeled_indices)} / {len(full_dataset)}"
    )

    train_ratio = args.dataset_split
    val_ratio = 0.1
    test_ratio = 1.0 - train_ratio - val_ratio

    total_len = len(labeled_dataset)
    train_size = int(train_ratio * total_len)
    val_size = int(val_ratio * total_len)
    test_size = total_len - train_size - val_size

    print(f">>> Building fixed train/validation/test splits with seed {args.split_seed}.")
    print(f"    Train: {train_size} | Val: {val_size} | Test: {test_size}")

    train_ds_fixed, val_ds_fixed, test_ds_fixed = random_split(
        labeled_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.split_seed)
    )

    all_seeds_auc = []
    all_seeds_aup = []
    all_seeds_auc_gt_80 = []
    all_seeds_auc_gt_85 = []
    all_seeds_auc_gt_90 = []

    for seed in args.seeds:
        print(f"\n[{'-'*15} Fine-tuning seed: {seed} {'-'*15}]")
        set_seed(seed)
        seed_log_dir = os.path.join(log_root, f"seed_{seed}")
        os.makedirs(seed_log_dir, exist_ok=True)

        collate_fn = build_collate_fn(tokenizer=tokenizer, max_length=mol_cfg.get('smiles_max_length', 256), use_smiles=use_smiles)
        train_loader = DataLoader(train_ds_fixed, batch_size=config['data']['batch_size'], shuffle=True, num_workers=config['data'].get('num_workers', 4), collate_fn=collate_fn)
        val_loader = DataLoader(val_ds_fixed, batch_size=config['data']['batch_size'], shuffle=False, num_workers=config['data'].get('num_workers', 4), collate_fn=collate_fn)
        test_loader = DataLoader(test_ds_fixed, batch_size=config['data']['batch_size'], shuffle=False, num_workers=config['data'].get('num_workers', 4), collate_fn=collate_fn)

        model = MicroMoleculeAligner(config).to(device)
        print(f"    # Loading pretrained checkpoint: {args.pretrained_ckpt}")
        checkpoint = torch.load(args.pretrained_ckpt, map_location=device)
        msg = model.load_state_dict(checkpoint, strict=False)
        print(f"       # Parameters initialized from scratch: {msg.missing_keys}")

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

        early_stopper = EarlyStopper(patience=config['train'].get('patience', 10), mode='max')
        best_val_auc = 0.0
        best_model_path = os.path.join(seed_log_dir, "best_classifier.pth")

        for epoch in range(config['train']['epochs']):
            train_loss = train_prediction(model, train_loader, optimizer, criterion, device, epoch)

            val_auc_list, val_aup_list = evaluate(model, val_loader, device)
            valid_val_auc = val_auc_list[~np.isnan(val_auc_list)]
            val_mean_auc = np.mean(valid_val_auc) if len(valid_val_auc) > 0 else 0

            print(f"    #Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Validation AUC: {val_mean_auc:.4f}")

            early_stopper(val_mean_auc)
            if val_mean_auc > best_val_auc:
                best_val_auc = val_mean_auc
                torch.save(model.state_dict(), best_model_path)
            if early_stopper.early_stop:
                print(f"        -> Early stopping triggered on the validation set.")
                break

        print(f">>> Evaluating the selected checkpoint on the held-out test set...")
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=device))

        test_auc_list, test_aup_list = evaluate(model, test_loader, device)
        valid_test_auc = test_auc_list[~np.isnan(test_auc_list)]
        valid_test_aup = test_aup_list[~np.isnan(test_aup_list)]
        test_mean_auc = np.mean(valid_test_auc) if len(valid_test_auc) > 0 else 0
        test_mean_aup = np.mean(valid_test_aup) if len(valid_test_aup) > 0 else 0

        if len(valid_test_auc) > 0:
            frac_gt_80 = np.mean(valid_test_auc > 0.8)
            frac_gt_85 = np.mean(valid_test_auc > 0.85)
            frac_gt_90 = np.mean(valid_test_auc > 0.9)
        else:
            frac_gt_80 = frac_gt_85 = frac_gt_90 = 0.0

        print(f"    === Test result for this seed: AUC: {test_mean_auc:.4f}, AUP: {test_mean_aup:.4f} ===")

        writer_auc.writerow(list(test_auc_list) + [test_mean_auc])
        writer_aup.writerow(list(test_aup_list) + [test_mean_aup])
        f_auc.flush()
        f_aup.flush()

        all_seeds_auc.append(test_mean_auc)
        all_seeds_aup.append(test_mean_aup)
        all_seeds_auc_gt_80.append(frac_gt_80)
        all_seeds_auc_gt_85.append(frac_gt_85)
        all_seeds_auc_gt_90.append(frac_gt_90)

    print("\n========================= Aggregate Results =========================")
    print(f"Final test AUC:  {np.mean(all_seeds_auc):.4f} ± {np.std(all_seeds_auc):.4f} ")
    print(f"Final test AUP:  {np.mean(all_seeds_aup):.4f} ± {np.std(all_seeds_aup):.4f} ")
    print(f"AUC>0.8: {np.mean(all_seeds_auc_gt_80):.4f} ± {np.std(all_seeds_auc_gt_80):.4f}")
    print(f"AUC>0.85: {np.mean(all_seeds_auc_gt_85):.4f} ± {np.std(all_seeds_auc_gt_85):.4f}")
    print(f"AUC>0.9: {np.mean(all_seeds_auc_gt_90):.4f} ± {np.std(all_seeds_auc_gt_90):.4f}")
    print("==========================================================================")

if __name__ == '__main__':
    main()
