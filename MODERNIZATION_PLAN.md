# VTNet Modernization Plan

## Why Modernize?
- Original code: Windows + Python <3.7 + pandas <1.0 (2018-era)
- No interactive debugging on cluster
- Have raw data + local GPU → perfect for clean rebuild

## What to Keep (Reference Only)

### 1. **Model Architecture** (Cell 5 in notebook)
- VTNet class: CNN + GRU hybrid architecture
- Input: scan path images (150x150) + time series (6 features)
- This is the core contribution - keep the architecture

### 2. **Data Processing Logic** (Cell 5: `st_pickle_loader`)
- Eye tracking features: GazeX, GazeY, Distance, Pupil (left/right)
- Preprocessing: averaging, filtering, padding to 3000 timesteps
- Scanpath image loading

### 3. **Cross-Validation Structure** (Cell 6)
- 10-fold CV with 80-20 train-val split
- Down-sampling for class balance
- Early stopping (patience=3)
- Metrics: sensitivity, specificity, AUC

### 4. **Tasks**
- pupil_calibration
- cookie_theft  
- reading

## Modern Tech Stack (2025)

```yaml
# environment_modern.yml
name: vtnet_modern
channels:
  - pytorch
  - conda-forge
  - defaults

dependencies:
  - python=3.11
  - pytorch::pytorch>=2.1
  - pytorch::torchvision>=0.16
  - pytorch::pytorch-cuda=12.1  # adjust to your GPU
  
  - pandas>=2.1
  - numpy>=1.24
  - scipy>=1.11
  - scikit-learn>=1.3
  - pillow>=10.0
  - matplotlib>=3.8
  
  - jupyter
  - ipykernel
  - tqdm  # progress bars
  
  - pip:
    - tensorboard  # modern logging
    - wandb  # optional: experiment tracking
```

## Step-by-Step Migration

### Phase 1: Data Preparation (Start Here!)
**Goal**: Convert raw data to modern format

```python
# 1_prepare_data.py
import pandas as pd
import numpy as np
from pathlib import Path
import pickle

def load_raw_data(raw_data_path):
    """Load raw eye tracking data"""
    # TODO: Adapt to your raw data format
    pass

def preprocess_sequence(df, max_length=3000):
    """
    Extract: GazeX, GazeY, DistanceL, DistanceR, PupilL, PupilR
    """
    # Average left/right gaze
    df['GazeX'] = (df['GazePointLeftX'] + df['GazePointRightX']) / 2
    df['GazeY'] = (df['GazePointLeftY'] + df['GazePointRightY']) / 2
    
    # Filter invalid (zero gaze points)
    df = df[df['GazeX'] > 0].copy()
    
    # Extract features
    features = df[['GazeX', 'GazeY', 'DistanceLeft', 
                   'DistanceRight', 'PupilLeft', 'PupilRight']].values
    
    # Pad/truncate to max_length
    if len(features) > max_length:
        features = features[-max_length:]
    else:
        pad_length = max_length - len(features)
        features = np.vstack([np.zeros((pad_length, 6)), features])
    
    return features

def save_processed(data, output_path):
    """Save in modern format (numpy .npz or parquet)"""
    np.savez_compressed(output_path, 
                       sequence=data['sequence'],
                       scanpath=data['scanpath'],
                       label=data['label'])

# Run for all tasks
for task in ['pupil_calibration', 'cookie_theft', 'reading']:
    process_task(task)
```

### Phase 2: Modern Dataset Class

```python
# dataset.py
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np

class VTNetDataset(Dataset):
    """Modern PyTorch Dataset for VTNet"""
    
    def __init__(self, data_dir, task, split='train', 
                 sequence_length=3000, img_size=150):
        self.data_dir = Path(data_dir)
        self.task = task
        self.split = split
        
        # Load file list
        self.samples = self._load_samples()
        
        # Image transforms
        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load sequence data
        data = np.load(sample['seq_path'])
        sequence = torch.FloatTensor(data['sequence'])
        
        # Load scanpath image
        img = Image.open(sample['img_path']).convert('L')
        scanpath = self.img_transform(img)
        
        label = sample['label']  # 0=control, 1=patient
        
        return {
            'sequence': sequence,
            'scanpath': scanpath,
            'label': label,
            'subject_id': sample['subject_id']
        }
```

### Phase 3: Modern VTNet Model

```python
# model.py
import torch
import torch.nn as nn

class VTNet(nn.Module):
    """Modernized VTNet with improvements"""
    
    def __init__(self, 
                 input_size=6,
                 hidden_size=256,
                 num_classes=2,
                 rnn_type='gru',
                 num_layers=1,
                 dropout=0.5):
        super().__init__()
        
        # CNN branch for scanpath
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 34 * 34, 50),  # adjust based on img_size
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # RNN branch for time series
        if rnn_type == 'gru':
            self.rnn = nn.GRU(input_size, hidden_size, num_layers, 
                             batch_first=True, dropout=dropout if num_layers > 1 else 0)
        elif rnn_type == 'lstm':
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers,
                              batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Fusion and classification
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size + 50, 20),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(20, num_classes)
        )
    
    def forward(self, scanpath, sequence):
        # CNN features
        cnn_feat = self.cnn(scanpath)
        
        # RNN features (take last output)
        rnn_out, _ = self.rnn(sequence)
        rnn_feat = rnn_out[:, -1, :]
        
        # Concatenate and classify
        combined = torch.cat([cnn_feat, rnn_feat], dim=1)
        logits = self.classifier(combined)
        
        return logits
```

### Phase 4: Modern Training Script

```python
# train.py
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import wandb  # optional

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        sequences = batch['sequence'].to(device)
        scanpaths = batch['scanpath'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(scanpaths, sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            sequences = batch['sequence'].to(device)
            scanpaths = batch['scanpath'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(scanpaths, sequences)
            preds = torch.softmax(outputs, dim=1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
    
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    
    # Calculate metrics
    from sklearn.metrics import roc_auc_score, accuracy_score
    
    pred_labels = preds.argmax(dim=1)
    acc = accuracy_score(labels, pred_labels)
    auc = roc_auc_score(labels, preds[:, 1])
    
    return {'accuracy': acc, 'auc': auc}

# Main training loop
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dataset
    train_dataset = VTNetDataset('data/', task='pupil_calibration', split='train')
    val_dataset = VTNetDataset('data/', task='pupil_calibration', split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    
    # Model
    model = VTNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Training
    for epoch in range(100):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch}: Loss={train_loss:.4f}, "
              f"Val Acc={val_metrics['accuracy']:.4f}, "
              f"Val AUC={val_metrics['auc']:.4f}")

if __name__ == '__main__':
    main()
```

## Your Action Plan

### Week 1: Setup & Data
1. ✅ Setup local environment with modern packages
2. ✅ Copy raw data to local machine
3. ✅ Write `1_prepare_data.py` to process raw data
4. ✅ Verify you can load and visualize samples

### Week 2: Model & Training
5. ✅ Implement modern `VTNet` class
6. ✅ Create `VTNetDataset` class
7. ✅ Test forward pass works
8. ✅ Start training on 1 task

### Week 3: Experiments
9. ✅ Implement 10-fold CV
10. ✅ Run experiments on all 3 tasks
11. ✅ Compare with original paper results

## Advantages of This Approach

✅ **Interactive debugging** - test each component immediately  
✅ **Modern tools** - PyTorch 2.x, Python 3.11, latest libraries  
✅ **Better practices** - proper dataset classes, tensorboard logging  
✅ **Reproducible** - clean environment.yml, proper random seeds  
✅ **Extensible** - easy to add new experiments  

## Once Working Locally → Transfer to Cluster

After it works locally, you can:
1. Package as clean Python scripts (not notebook)
2. Test on cluster with small subset
3. Scale up batch jobs with confidence

## Resources

Keep the old notebook as **architecture reference only**. Don't try to run it.

Focus on recreating the **experiment** not the **code**.



