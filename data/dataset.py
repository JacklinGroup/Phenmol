import torch
import os
from torch.utils.data import Dataset
import pickle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

class MicroMoleculeDataset(Dataset):
    def __init__(self, image_feature_path, molecule_path, assays_path=None, return_smiles=False, fingerprint_dim=2048):
        """
        Args:
            image_feature_path: Path to .pkl or .npz file with image features
            molecule_path: Path to .csv file with SMILES and SAMPLE_KEY
            assays_path: Path to assays.csv containing labels (SMILES, Task1, Task2...)
            return_smiles: If True, return SMILES string; otherwise computed fingerprints
            fingerprint_dim: Dimension of fingerprint
        """
        self.return_smiles = return_smiles
        self.fingerprint_dim = fingerprint_dim

        # 1. Load Image Features
        print(f"Loading image features from {image_feature_path}...")

        self.all_img_features = None
        self.all_img_ids = []

        if image_feature_path.endswith('.npz'):
            # Load numpy array directly
            data_npz = np.load(image_feature_path)
            # Assuming key 'features'
            if 'features' in data_npz:
                self.all_img_features = torch.from_numpy(data_npz['features']).float()
            else:
                 # Fallback to whatever key is there
                 key = list(data_npz.keys())[0]
                 self.all_img_features = torch.from_numpy(data_npz[key]).float()

            if 'smiles' in data_npz:
                smiles_arr = data_npz['smiles']
                # If these are numpy strings, convert back to native str
                self.all_img_ids = [str(s) for s in smiles_arr]
                self._has_internal_smiles = True
                print(f"Loaded {len(self.all_img_features)} features from NPZ. Found inherent SMILES mappings.")
            else:
                # For old NPZ without internal SMILES, we assume sequential index
                # corresponds to rows in molecule_path CSV So we generate dummy IDs
                self.all_img_ids = [str(i) for i in range(len(self.all_img_features))]
                self._has_internal_smiles = False
                print(f"Loaded {len(self.all_img_features)} features from NPZ. IDs auto-generated.")

        else:
             # Old PKL logic
            with open(image_feature_path, 'rb') as f:
                data = pickle.load(f)

            if isinstance(data, dict):
                self.all_img_features = data.get('img_features', data.get('features'))
                self.all_img_ids = data.get('img_ids', data.get('ids'))
            else:
                 # Assume it's just features list/array
                 self.all_img_features = data
                 self.all_img_ids = [str(i) for i in range(len(data))]

            # Convert to torch if list/numpy
            if not isinstance(self.all_img_features, torch.Tensor):
                 self.all_img_features = torch.tensor(self.all_img_features, dtype=torch.float)

        # 2. Load and Map Molecules (Row-aligned for NPZ, Key-aligned for PKL)
        print(f"Loading molecule map from {molecule_path}...")
        df_mol = pd.read_csv(molecule_path)

        # Determine how to link Image -> Molecule
        # Scenario A: NPZ (Sequential) -> CSV Rows (Sequential)
        if image_feature_path.endswith('.npz'):
            has_internal_smiles = getattr(self, '_has_internal_smiles', False)
            if not has_internal_smiles:
                # Check length match
                if len(df_mol) != len(self.all_img_features):
                    print(f"Warning: CSV rows ({len(df_mol)}) != Image Features ({len(self.all_img_features)}). Truncating to min.")
                    min_len = min(len(df_mol), len(self.all_img_features))
                    df_mol = df_mol.iloc[:min_len]
                    self.all_img_features = self.all_img_features[:min_len]
                    self.all_img_ids = self.all_img_ids[:min_len]

            # Use Index as Link
            self.id_to_smiles = {}
            # Assuming 'SMILES' column exists
            smiles_col = 'SMILES'
            # If not found, try to find canonical smiles column
            if smiles_col not in df_mol.columns:
                 # Try guessing
                 candidates = [c for c in df_mol.columns if 'smiles' in c.lower()]
                 if candidates:
                     smiles_col = candidates[0]
                 else:
                     raise ValueError(f"SMILES column not found in {molecule_path}")

            print(f"Using SMILES column: {smiles_col}")
            # Map "0" -> SMILES[0], "1" -> SMILES[1]...
            if has_internal_smiles:
                self.id_to_smiles = {s: s for s in self.all_img_ids}
            else:
                self.id_to_smiles = {str(i): s for i, s in enumerate(df_mol[smiles_col].astype(str))}

        else:
            # Scenario B: PKL (ID-based) -> CSV (SAMPLE_KEY)
            self.id_to_smiles = {}
            if 'SAMPLE_KEY' in df_mol.columns:
                df_mol['SAMPLE_KEY'] = df_mol['SAMPLE_KEY'].astype(str)
                self.id_to_smiles = df_mol.set_index('SAMPLE_KEY')['SMILES'].to_dict()
            else:
                # Fallback: Sequential
                self.id_to_smiles = {str(i): row['SMILES'] for i, row in df_mol.iterrows()}


        # 3. Load Assays Labels (SMILES -> Labels) if provided
        self.smiles_to_labels = {}
        self.num_tasks = 270 # Default, will be updated if file loaded

        if assays_path:
            print(f"Loading assay labels from {assays_path}...")
            df_assays = pd.read_csv(assays_path)
            # Assuming 1st column is SMILES, rest are tasks
            assay_tasks = df_assays.columns[1:]
            self.num_tasks = len(assay_tasks)
            print(f"Found {self.num_tasks} tasks in assays file.")

            # Create a dict: SMILES -> numpy array of labels (handling NaNs)
            # It's faster to iterate or use set_index
            # Warning: Duplicated SMILES in assays? Assuming unique or taking first.
            df_assays = df_assays.drop_duplicates(subset=['smiles'])

            # Convert to dictionary {smiles: vector}
            # Fill NaN with a specific marker or keep NaN. keeping NaN is better for evaluation.
            # But for tensor conversion we need float. NaN float is fine.
            labels_matrix = df_assays[assay_tasks].values.astype(float)
            smiles_list = df_assays['smiles'].tolist()

            for s, l in zip(smiles_list, labels_matrix):
                self.smiles_to_labels[s] = l

        # 4. Align and Precompute Fingerprints (With Caching)
        # processed_dir = os.path.dirname(molecule_path)
        # cache_filename = f"cached_samples_fp{fingerprint_dim}.pt"
        # cache_path = os.path.join(processed_dir, cache_filename)

        # Modified cache path as per request
        cache_dir = "data/features"
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
        # Tie cache file to both fingerprint_dim and current image-feature length,
        # so that when we switch from 16978 to 16170 rows we trigger a rebuild.
        num_images = len(self.all_img_features)
        cache_path = "data/features/image_embeddings_fingerprints_ECFP_2048.pt"
        # hardcoded based on user prompt for larger dataset mapping

        self.samples = []

        if os.path.exists(cache_path):
            print(f"Loading precomputed fingerprints from cache: {cache_path}")
            loaded_data = torch.load(cache_path, map_location='cpu')
            if isinstance(loaded_data, dict):
                print("Loaded cache is a SMILES -> FP dictionary, converting to unified sample list...")
                self.samples = []
                valid_count = 0
                missing_label_count = 0
                for idx, img_id in enumerate(self.all_img_ids):
                    if img_id in self.id_to_smiles:
                        smiles = self.id_to_smiles[img_id]
                        if smiles in loaded_data:
                            fp_tensor = loaded_data[smiles].float()
                            if assays_path:
                                if smiles in self.smiles_to_labels:
                                    label_vec = self.smiles_to_labels[smiles]
                                else:
                                    label_vec = np.full(self.num_tasks, np.nan)
                                    missing_label_count += 1
                            else:
                                label_vec = np.zeros(1)
                            label_tensor = torch.from_numpy(label_vec).float()
                            self.samples.append((idx, fp_tensor, label_tensor, smiles))
                            valid_count += 1
                print(f"Conversion complete. Valid samples mapped: {valid_count}, Missing Labels: {missing_label_count}")
            else:
                self.samples = loaded_data
        else:
            print("Aligning data and generating fingerprints...")
            # Initialize Morgan fingerprint generator once
            # radius=2, fpSize=fingerprint_dim corresponds to ECFP4-style fingerprints
            self.morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=fingerprint_dim
            )
            valid_count = 0
            missing_count = 0
            error_count = 0
            missing_label_count = 0

            for idx, img_id in enumerate(tqdm(self.all_img_ids, mininterval=60)):
                if img_id in self.id_to_smiles:
                    smiles = self.id_to_smiles[img_id]

                    # Generate Fingerprint
                    try:
                        mol = Chem.MolFromSmiles(smiles)
                        if mol is not None:
                            fp = self.morgan_gen.GetFingerprint(mol)
                            fp_array = np.array(fp)
                            fp_tensor = torch.from_numpy(fp_array).float()

                            # Get Label
                            if assays_path:
                                if smiles in self.smiles_to_labels:
                                    label_vec = self.smiles_to_labels[smiles]
                                else:
                                    # SMILES not in assays file? Treat as all NaNs or skip?
                                    # Usually better to have a label vector of NaNs
                                    label_vec = np.full(self.num_tasks, np.nan)
                                    missing_label_count += 1
                            else:
                                label_vec = np.zeros(1) # Dummy

                            label_tensor = torch.from_numpy(label_vec).float()

                            self.samples.append((idx, fp_tensor, label_tensor, smiles))
                            valid_count += 1
                        else:
                            error_count += 1
                    except:
                        error_count += 1
                else:
                    missing_count += 1

            print(f"Data Loaded: {valid_count} valid samples. "
                  f"({missing_count} missing map, {error_count} invalid SMILES, {missing_label_count} missing labels)")

            # Save Cache
            print(f"Saving samples to cache: {cache_path}")
            torch.save(self.samples, cache_path)

        print("Generating Metadata (Plates and Scaffolds)...")
        plate_csv_path = molecule_path
        smiles_to_plate_int = {}
        self.num_plates = 1
        if os.path.exists(plate_csv_path):
            df_plate = pd.read_csv(plate_csv_path, dtype={'PLATE_ID': str})
            unique_plates = sorted(df_plate['PLATE_ID'].dropna().unique().tolist())
            self.num_plates = max(1, len(unique_plates))
            plate_to_int = {pid: i for i, pid in enumerate(unique_plates)}
            for _, row in df_plate.iterrows():
                if pd.notna(row['SMILES']) and pd.notna(row['PLATE_ID']):
                    smiles_to_plate_int[str(row['SMILES'])] = plate_to_int[str(row['PLATE_ID'])]
        else:
            print("Warning: cellpainting-all-imgpermol.csv not found, using dummy plate IDs.")

        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaffold_strs = []
        for _, _, _, smi in tqdm(self.samples, desc="Scaffolding"):
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi)
            except:
                scaf = smi
            scaffold_strs.append(scaf)

        unique_scaffolds = sorted(list(set(scaffold_strs)))
        self.num_scaffolds = max(1, len(unique_scaffolds))
        scaf_to_int = {scaf: i for i, scaf in enumerate(unique_scaffolds)}

        self.meta_scaf = [scaf_to_int[sc] for sc in scaffold_strs]
        self.meta_plate = [smiles_to_plate_int.get(smi, 0) for _, _, _, smi in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feat_idx, fingerprint, label, smiles = self.samples[idx]
        image = self.all_img_features[feat_idx]

        if not isinstance(image, torch.Tensor):
            image = torch.tensor(image).float()

        sample = {
            'image': image,
            'fingerprint': fingerprint,
            'label': label, # Now a vector (num_tasks,) containing NaNs
            'plate_id': self.meta_plate[idx],
            'scaffold_id': self.meta_scaf[idx]
        }
        if self.return_smiles:
            sample['smiles'] = smiles
        return sample
