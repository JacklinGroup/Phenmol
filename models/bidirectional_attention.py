import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, kv=None, key_padding_mask=None, attn_mask=None, return_attn=False):
        """
        x: query (B, L, D)
        kv: key/value (B, S, D). If None, self-attention.
        """
        if kv is None:
            kv = x

        residual = x
        x, attn_weights = self.attn(
            query=x,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=return_attn,
            average_attn_weights=False
        )
        x = self.dropout(x)
        x = self.norm(residual + x)
        if return_attn:
            return x, attn_weights
        return x

class FeedForward(nn.Module):
    def __init__(self, embed_dim, intermediate_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, intermediate_dim)
        self.act = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(intermediate_dim, embed_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        residual = x
        x = self.act(self.fc1(x))
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        x = self.norm(residual + x)
        return x

class BidirectionalCrossAttentionLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, intermediate_dim, dropout=0.1):
        super().__init__()

        # Image Stream
        self.img_self_attn = MultiheadAttention(embed_dim, num_heads, dropout)
        self.img_cross_attn = MultiheadAttention(embed_dim, num_heads, dropout)
        self.img_ff = FeedForward(embed_dim, intermediate_dim, dropout)

        # Molecule Stream
        self.mol_self_attn = MultiheadAttention(embed_dim, num_heads, dropout)
        self.mol_cross_attn = MultiheadAttention(embed_dim, num_heads, dropout)
        self.mol_ff = FeedForward(embed_dim, intermediate_dim, dropout)

    def forward(self, img_feats, mol_feats,
                img_mask=None, mol_mask=None, return_attn=False):

        # --- Image Stream ---
        # 1. Self Attention (Image)
        img_x = self.img_self_attn(img_feats, key_padding_mask=img_mask)

        # --- Molecule Stream ---
        # 1. Self Attention (Molecule)
        mol_x = self.mol_self_attn(mol_feats, key_padding_mask=mol_mask)

        # --- Cross Attention ---
        # 2. Image attends to Molecule (Q=Img, K=Mol, V=Mol)
        # Note: key_padding_mask here refers to the Key's mask (Molecule)
        if return_attn:
            img_cross, img_to_mol_attn = self.img_cross_attn(
                img_x, kv=mol_x, key_padding_mask=mol_mask, return_attn=True
            )
        else:
            img_cross = self.img_cross_attn(img_x, kv=mol_x, key_padding_mask=mol_mask)

        # 2. Molecule attends to Image (Q=Mol, K=Img, V=Img)
        # Note: key_padding_mask here refers to the Key's mask (Image)
        if return_attn:
            mol_cross, mol_to_img_attn = self.mol_cross_attn(
                mol_x, kv=img_x, key_padding_mask=img_mask, return_attn=True
            )
        else:
            mol_cross = self.mol_cross_attn(mol_x, kv=img_x, key_padding_mask=img_mask)

        # --- Feed Forward ---
        # 3. FFN
        img_out = self.img_ff(img_cross)
        mol_out = self.mol_ff(mol_cross)

        if return_attn:
            attn_info = {
                'img_to_mol': img_to_mol_attn,
                'mol_to_img': mol_to_img_attn,
            }
            return img_out, mol_out, attn_info
        return img_out, mol_out

class BidirectionalCrossAttentionStack(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Default Parameters if not in config
        params = config.get('model', {}).get('bi_attention', {})

        embed_dim = params.get('hidden_dim', 768)
        num_heads = params.get('num_heads', 12)
        num_layers = params.get('num_layers', 4)
        intermediate_dim = params.get('intermediate_dim', 3072)
        dropout = params.get('dropout', 0.1)

        self.layers = nn.ModuleList([
            BidirectionalCrossAttentionLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                intermediate_dim=intermediate_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, img_feats, mol_feats, img_mask=None, mol_mask=None, return_attn=False):
        """
        img_feats: (B, S_img, D)
        mol_feats: (B, S_mol, D)
        img_mask: (B, S_img) - True/1 for padding (Optional, usually None for dense Img)
        mol_mask: (B, S_mol) - True/1 for padding (0 for valid in typical torch transformers? check below)

        Note on PyTorch MultiheadAttention key_padding_mask:
        If boolean tensor: True indicates value should be ignored.
        """

        # Ensure masks are boolean (True for padding) if provided as float (1 for valid)
        # Assuming input masks: 1 for valid, 0 for padding (standard in this repo's dataset?)
        # Let's standardize: Internal module expects True for PADDING.

        internal_img_mask = None
        if img_mask is not None:
            # If mask is (B, S) with 1=valid, 0=pad
            # Torch wants True=pad
            internal_img_mask = (img_mask == 0)

        internal_mol_mask = None
        if mol_mask is not None:
            internal_mol_mask = (mol_mask == 0)

        attn_history = [] if return_attn else None
        for layer in self.layers:
            if return_attn:
                img_feats, mol_feats, attn_info = layer(
                    img_feats,
                    mol_feats,
                    img_mask=internal_img_mask,
                    mol_mask=internal_mol_mask,
                    return_attn=True,
                )
                attn_history.append(attn_info)
            else:
                img_feats, mol_feats = layer(
                    img_feats,
                    mol_feats,
                    img_mask=internal_img_mask,
                    mol_mask=internal_mol_mask,
                )

        if return_attn:
            return img_feats, mol_feats, attn_history
        return img_feats, mol_feats
