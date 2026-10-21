import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, image_features, molecule_features, temp=0.07):
        """
        InfoNCE Loss
        image_features: (B, D)
        molecule_features: (B, D)
        temp: temperature parameter, can be a scalar or a learnable parameter tensor
        """
        # Normalize
        image_features = F.normalize(image_features, dim=-1)
        molecule_features = F.normalize(molecule_features, dim=-1)

        logits = torch.matmul(image_features, molecule_features.T) / temp

        labels = torch.arange(image_features.size(0)).to(image_features.device)

        loss_i2m = F.cross_entropy(logits, labels)
        loss_m2i = F.cross_entropy(logits.T, labels)

        return (loss_i2m + loss_m2i) / 2

class MatchingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        """
        logits: (B, 2) - Match/Not Match scores
        targets: (B,) - 1 for match, 0 for not match
        """
        return self.criterion(logits, targets)

import torch.nn.functional as F

def orthogonal_loss(shared, private):
    """Orthogonality loss for shared/private disentanglement."""
    shared = F.normalize(shared, dim=-1)
    private = F.normalize(private, dim=-1)
    return (shared * private).sum(dim=-1).pow(2).mean()

def scaffold_contrastive_loss(mol_private, scaffold_ids, temp=0.07):
    """Supervised contrastive loss over molecular scaffolds."""
    # mol_private: (B, D)
    # scaffold_ids: (B,)
    dev = mol_private.device
    mol_private = F.normalize(mol_private, dim=-1)

    # Cosine similarity matrix: (B, B)
    logits = torch.matmul(mol_private, mol_private.T) / temp

    # Create mask where target == target.T
    labels = scaffold_ids.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(dev)

    # Remove self-contrast cases
    # self-mask: diagonal is zero
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(mol_private.shape[0]).view(-1, 1).to(dev),
        0
    )

    mask = mask * logits_mask

    # compute log_prob
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

    # compute mean of log-likelihood over positive
    # To handle when no positive exists in the batch, sum(1) could be 0
    mask_sum = mask.sum(1)
    mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)
    mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum

    # loss
    loss = -mean_log_prob_pos
    # Only average over samples that have at least one positive
    valid_samples = (mask.sum(1) > 0).float()
    if valid_samples.sum() > 0:
         return (loss * valid_samples).sum() / valid_samples.sum()
    else:
         return mol_private.sum() * 0.0 # returns 0 but differentiable
