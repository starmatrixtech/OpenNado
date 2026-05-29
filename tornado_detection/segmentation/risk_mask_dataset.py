import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

class RadarRiskMaskDataset(Dataset):
    """Dataset that loads actual radar reflectivity + risk masks."""
    
    def __init__(self, mask_dir, input_dir):
        self.mask_dir = Path(mask_dir)
        self.input_dir = Path(input_dir)
        self.samples = []
        
        mask_files = sorted(self.mask_dir.glob('*.npy'))
        
        for mask_file in mask_files:
            input_file = self.input_dir / mask_file.name
            if input_file.exists():
                self.samples.append({
                    'mask_path': mask_file,
                    'input_path': input_file
                })
        
        tornado = sum(1 for s in self.samples if np.load(s['mask_path'])[1].max() > 0)
        print(f"Loaded {len(self.samples)} radar+mask pairs ({tornado} tornado)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load pre-computed radar input (3, 256, 256)
        input_tensor = np.load(sample['input_path'])
        input_tensor = torch.from_numpy(input_tensor).float()
        
        # Load mask (2, 256, 256)
        mask = np.load(sample['mask_path'])
        mask_tensor = torch.from_numpy(mask).float()
        
        return input_tensor, mask_tensor
