import torch
import torch.nn as nn
import torch.nn.functional as F

from .projection_module import ModalityProjection
from .feature_disentangle import DisentangleModule, SimplePredictor, BatchDiscriminator
from .bidirectional_attention import BidirectionalCrossAttentionStack
from utils.losses import orthogonal_loss

class MicroMoleculeAligner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        embed_dim = config['model'].get('hidden_dim', 512)
        vis_dim = config['model'].get('vision_encoder', {}).get('input_dim', 512)
        mol_dim = config['model'].get('molecule_encoder', {}).get('fingerprint_dim', 2048)

        self.vision_proj = ModalityProjection(vis_dim, embed_dim)
        self.molecule_proj = ModalityProjection(mol_dim, embed_dim)

        self.mol_disentangle = DisentangleModule(embed_dim, embed_dim)
        self.vis_disentangle = DisentangleModule(embed_dim, embed_dim)

        self.bi_attention = BidirectionalCrossAttentionStack(config)

        self.temp = nn.Parameter(torch.ones([]) * 0.07)
        self.shared_vision_proj = nn.Linear(embed_dim, embed_dim)
        self.shared_molecule_proj = nn.Linear(embed_dim, embed_dim)

        if 'prediction' in config['model']:
            pred_cfg = config['model']['prediction']
            self.predictor = SimplePredictor(
                input_dim=embed_dim * 3,
                num_experts=4,
                output_dim=pred_cfg.get('num_classes', 1)
            )

        num_plates = config['model'].get('num_plates', 1)
        self.plate_clf_private = BatchDiscriminator(embed_dim, num_plates, use_grl=False)
        self.plate_clf_shared = BatchDiscriminator(embed_dim, num_plates, use_grl=True)

        num_scaffolds = config['model'].get('num_scaffolds', 1)
        self.scaffold_clf_private = BatchDiscriminator(embed_dim, num_scaffolds, use_grl=False)

        self.itm_head = nn.Linear(embed_dim * 3, 2)

    def forward(self, images, fingerprints=None, input_ids=None, attention_mask=None, return_private=False, grl_alpha=1.0):
        """Run the pretraining forward pass and return aligned and private outputs."""
        if fingerprints is not None:
            mol_raw = fingerprints
            if not getattr(self, '_logged_feat_type', False):
                print(">>> Molecular input: precomputed fingerprints")
                self._logged_feat_type = True
        else:
            mol_raw = input_ids
            if not getattr(self, '_logged_feat_type', False):
                print(">>> Molecular input: tokenized SMILES IDs")
                self._logged_feat_type = True

        mol_emb = self.molecule_proj(mol_raw)
        vis_emb = self.vision_proj(images)

        mol_shared, mol_private = self.mol_disentangle(mol_emb)
        vis_shared, vis_private = self.vis_disentangle(vis_emb)

        loss_ortho = orthogonal_loss(mol_shared, mol_private) + orthogonal_loss(vis_shared, vis_private)

        mol_feat = F.normalize(self.shared_molecule_proj(mol_shared), dim=-1)
        image_feat = F.normalize(self.shared_vision_proj(vis_shared), dim=-1)

        pred_plate_priv = self.plate_clf_private(vis_private)
        pred_plate_shared = self.plate_clf_shared(vis_shared, alpha=grl_alpha)

        pred_scaffold_priv = self.scaffold_clf_private(mol_private)

        if return_private:
            return image_feat, mol_feat, loss_ortho, vis_private, mol_private, pred_plate_priv, pred_plate_shared, pred_scaffold_priv
        return image_feat, mol_feat, loss_ortho, pred_plate_priv, pred_plate_shared, pred_scaffold_priv

    def get_fused_representation(self, images, fingerprints=None, input_ids=None, attention_mask=None):
        """Build the fused representation used by the prediction head."""
        mol_raw = fingerprints if fingerprints is not None else input_ids
        mol_emb = self.molecule_proj(mol_raw)
        vis_emb = self.vision_proj(images)

        mol_shared, mol_private = self.mol_disentangle(mol_emb)
        vis_shared, vis_private = self.vis_disentangle(vis_emb)

        image_seq = vis_shared.unsqueeze(1)
        mol_seq = mol_shared.unsqueeze(1)

        image_fused_seq, mol_fused_seq = self.bi_attention(
            img_feats=image_seq,
            mol_feats=mol_seq,
            mol_mask=None
        )

        image_feat_fused = image_fused_seq.squeeze(1)
        mol_feat_fused = mol_fused_seq.squeeze(1)

        fused_feat = torch.cat([mol_feat_fused, image_feat_fused, mol_private], dim=-1)
        return fused_feat

    def forward_prediction(self, images, fingerprints=None, input_ids=None, attention_mask=None):
        """Run downstream prediction."""
        fused_feat = self.get_fused_representation(
            images,
            fingerprints=fingerprints,
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        prediction = self.predictor(fused_feat)
        return prediction

    def forward_itm(self, images, fingerprints=None, input_ids=None, attention_mask=None):
        """Run the image-text matching head."""
        fused_feat = self.get_fused_representation(
            images,
            fingerprints=fingerprints,
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return self.itm_head(fused_feat)
