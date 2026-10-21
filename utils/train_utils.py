import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from utils.losses import scaffold_contrastive_loss

def _compute_grl_alpha(schedule, epoch, total_epochs, min_alpha, max_alpha):
    if total_epochs <= 1:
        return float(max_alpha)

    progress = min(max(epoch / float(total_epochs - 1), 0.0), 1.0)
    if schedule == 'constant':
        return float(max_alpha)
    if schedule == 'linear':
        return float(min_alpha + (max_alpha - min_alpha) * progress)
    if schedule == 'cosine':
        cosine_progress = 0.5 * (1.0 - np.cos(np.pi * progress))
        return float(min_alpha + (max_alpha - min_alpha) * cosine_progress)
    raise ValueError(f"Unsupported grl_alpha_schedule: {schedule}")


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion_itc,
    criterion_itm,
    itm_weight,
    device,
    epoch,
    lm_weight=0.0,
    accum_steps=1,
    w_itc=1.0,
    w_ortho=0.5,
    w_batch_private=0.2,
    w_batch_shared=0.2,
    w_scf=0.2,
    grl_alpha_schedule='constant',
    grl_alpha_min=1.0,
    grl_alpha_max=1.0,
    total_epochs=1,
):
    model.train()
    total_loss = 0
    total_itc_loss = 0.0
    total_ortho_loss = 0.0
    total_batch_private_loss = 0.0
    total_batch_shared_loss = 0.0
    total_batch_loss = 0.0
    total_scf_loss = 0.0
    total_itm_loss = 0.0
    total_batches = 0
    plate_private_correct = 0
    plate_private_total = 0
    plate_shared_correct = 0
    plate_shared_total = 0
    grl_alpha = _compute_grl_alpha(grl_alpha_schedule, epoch, total_epochs, grl_alpha_min, grl_alpha_max)

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}", mininterval=60, disable=True)
    optimizer.zero_grad()
    for i, batch in enumerate(pbar):
        images = batch['image'].to(device)
        fingerprints = batch.get('fingerprint')
        input_ids = batch.get('input_ids')# SMILES Token IDs
        attention_mask = batch.get('attention_mask')# Attention Mask
        if fingerprints is not None:
            fingerprints = fingerprints.to(device)
        if input_ids is not None:
            input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Forward ITC
        image_feat, mol_feat, loss_ortho, vis_private, mol_private, pred_plate_priv, pred_plate_shared, pred_scaffold_priv = model(
            images,
            fingerprints=fingerprints,
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_private=True,
            grl_alpha=grl_alpha,
        )
        with torch.no_grad():
            model.temp.clamp_(0.001, 0.5)
        itc_loss = criterion_itc(image_feat, mol_feat, temp=model.temp)

        plate_id = batch.get('plate_id')
        scaffold_id = batch.get('scaffold_id')

        loss_batch_private = torch.tensor(0.0, device=device)
        loss_batch_shared = torch.tensor(0.0, device=device)
        if plate_id is not None and pred_plate_priv is not None:
            plate_id = plate_id.to(device)
            loss_batch_private = F.cross_entropy(pred_plate_priv, plate_id)
            with torch.no_grad():
                pred_priv_cls = pred_plate_priv.argmax(dim=1)
                plate_private_correct += int((pred_priv_cls == plate_id).sum().item())
                plate_private_total += int(plate_id.numel())
            if pred_plate_shared is not None:
                loss_batch_shared = F.cross_entropy(pred_plate_shared, plate_id)
                with torch.no_grad():
                    pred_shared_cls = pred_plate_shared.argmax(dim=1)
                    plate_shared_correct += int((pred_shared_cls == plate_id).sum().item())
                    plate_shared_total += int(plate_id.numel())
        loss_batch = loss_batch_private + loss_batch_shared

        loss_scf = torch.tensor(0.0, device=device)
        if scaffold_id is not None and pred_scaffold_priv is not None:
            scaffold_id = scaffold_id.to(device)
            loss_scf = F.cross_entropy(pred_scaffold_priv, scaffold_id)

        loss = (
            (w_itc * itc_loss)
            + (w_ortho * loss_ortho)
            + (w_batch_private * loss_batch_private)
            + (w_batch_shared * loss_batch_shared)
            + (w_scf * loss_scf)
        )
        itm_loss_value = 0.0

        if criterion_itm is not None and itm_weight > 0:
            with torch.no_grad():
                batch_size = image_feat.size(0)
                weights_i2m = torch.ones(batch_size, batch_size, device=device)
                weights_i2m.fill_diagonal_(0)
                neg_idx_m = torch.multinomial(weights_i2m, 1).squeeze()

            logits_pos = model.forward_itm(
                images,
                fingerprints=fingerprints,
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            neg_fingerprints = fingerprints[neg_idx_m] if fingerprints is not None else None
            neg_input_ids = input_ids[neg_idx_m] if input_ids is not None else None
            neg_attention_mask = attention_mask[neg_idx_m] if attention_mask is not None else None

            logits_neg = model.forward_itm(
                images,
                fingerprints=neg_fingerprints,
                input_ids=neg_input_ids,
                attention_mask=neg_attention_mask
            )

            logits = torch.cat([logits_pos, logits_neg], dim=0)
            targets = torch.cat([
                torch.ones(images.shape[0], device=images.device),
                torch.zeros(images.shape[0], device=images.device)
            ]).long()
            itm_loss = criterion_itm(logits, targets)
            itm_loss_value = itm_loss.item()
            loss = loss + itm_weight * itm_loss

        total_itc_loss += float(itc_loss.item())
        total_ortho_loss += float(loss_ortho.item())
        total_batch_private_loss += float(loss_batch_private.item())
        total_batch_shared_loss += float(loss_batch_shared.item())
        total_batch_loss += float(loss_batch.item())
        total_scf_loss += float(loss_scf.item())
        total_itm_loss += float(itm_loss_value)
        total_batches += 1


        loss = loss / accum_steps
        loss.backward()

        if ((i + 1) % accum_steps == 0) or (i + 1 == len(dataloader)):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        actual_loss = loss.item() * accum_steps
        total_loss += actual_loss
        pbar.set_postfix({'loss': actual_loss})

    denom = max(total_batches, 1)
    return {
        'loss': total_loss / max(len(dataloader), 1),
        'itc_loss': total_itc_loss / denom,
        'loss_ortho': total_ortho_loss / denom,
        'loss_batch_private': total_batch_private_loss / denom,
        'loss_batch_shared': total_batch_shared_loss / denom,
        'loss_batch': total_batch_loss / denom,
        'loss_scf': total_scf_loss / denom,
        'itm_loss': total_itm_loss / denom,
        'batch_private_acc': (plate_private_correct / plate_private_total) if plate_private_total > 0 else float('nan'),
        'batch_shared_acc': (plate_shared_correct / plate_shared_total) if plate_shared_total > 0 else float('nan'),
        'grl_alpha': float(grl_alpha),
    }

def train_prediction(model, dataloader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0

    pbar = tqdm(dataloader, desc=f"Pred Epoch {epoch}", mininterval=60, disable=True)
    for batch in pbar:
        images = batch['image'].to(device)
        fingerprints = batch.get('fingerprint')
        input_ids = batch.get('input_ids')
        attention_mask = batch.get('attention_mask')
        if fingerprints is not None:
            fingerprints = fingerprints.to(device)
        if input_ids is not None:
            input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        labels = batch['label'].to(device)
        outputs = model.forward_prediction(
            images,
            fingerprints=fingerprints,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        mask = ~torch.isnan(labels)
        if mask.sum() == 0:
            continue

        valid_outputs = outputs[mask]
        valid_labels = labels[mask]
        loss = criterion(valid_outputs, valid_labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})

    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    from utils.metrics import cal_rocauc, cal_aup

    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Eval", mininterval=60, disable=True):
            images = batch['image'].to(device)
            fingerprints = batch.get('fingerprint')
            input_ids = batch.get('input_ids')
            attention_mask = batch.get('attention_mask')
            if fingerprints is not None:
                fingerprints = fingerprints.to(device)
            if input_ids is not None:
                input_ids = input_ids.to(device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch['label']
            outputs = model.forward_prediction(
                images,
                fingerprints=fingerprints,
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            outputs = torch.sigmoid(outputs)
            y_true.append(labels)
            y_pred.append(outputs.cpu())

    y_true = torch.cat(y_true, dim=0).numpy()
    y_pred = torch.cat(y_pred, dim=0).numpy()
    auc_list = cal_rocauc(y_true, y_pred)# ROC-AUC
    aup_list = cal_aup(y_true, y_pred)# PR-AUC

    return auc_list, aup_list
