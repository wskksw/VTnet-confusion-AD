# VTNet Modernization - Quick Start Guide

## 🚀 Initial Setup (Do This First)

### 1. Create Fresh Environment

```bash
cd ~/projects/VTNet

# Create new environment
conda env create -f environment_modern.yml

# Activate it
conda activate vtnet_modern

# Verify PyTorch GPU access
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

### 2. Understand Your Raw Data

**Before writing any code**, explore what you have:

```bash
# Navigate to the raw data
cd "/path/to/raw/data"  # adjust this

# What files exist?
ls -lh

# Are they CSV? Excel? MATLAB files?
file *

# Try to open one and see the structure
```

📋 **Document this**: What format? What columns? One file per subject? Per task?

### 3. Create Project Structure

```bash
cd ~/projects/VTNet

# Create modern structure
mkdir -p {data/{raw,processed,splits},models,logs,notebooks,scripts}

# The layout:
# data/
#   raw/              <- Copy your raw eye tracking data here
#   processed/        <- Converted .npz files will go here
#   splits/           <- CV fold definitions
# models/             <- Saved model checkpoints
# logs/               <- Training logs
# notebooks/          <- Jupyter notebooks for exploration
# scripts/            <- Python scripts (.py files)
```

## 📊 Phase 1: Data Exploration (Do This in Jupyter)

Create `notebooks/01_explore_data.ipynb`:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# TODO: Adjust to your actual data path
RAW_DATA_PATH = Path("/path/to/raw/eye_tracking/data")

# Step 1: Load ONE sample file
sample_file = list(RAW_DATA_PATH.glob("*.csv"))[0]  # or .txt, .mat, etc
print(f"Loading: {sample_file}")

# Step 2: Load it (adjust based on file type)
df = pd.read_csv(sample_file)  # or pd.read_excel, scipy.io.loadmat, etc

# Step 3: Explore
print(df.head())
print(df.columns)
print(df.shape)
print(df.describe())

# Step 4: Plot some gaze data
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(df['GazePointX'][:1000], df['GazePointY'][:1000], 'o-', markersize=2)
plt.title('Gaze Path (first 1000 points)')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(1, 2, 2)
plt.plot(df['PupilLeft'][:1000], label='Left')
plt.plot(df['PupilRight'][:1000], label='Right')
plt.title('Pupil Size Over Time')
plt.legend()
plt.tight_layout()
plt.show()

# Step 5: Identify what you need
# Based on old code, you need:
# - GazePointLeftX, GazePointLeftY
# - GazePointRightX, GazePointRightY  
# - DistanceLeft, DistanceRight
# - PupilLeft, PupilRight

required_cols = ['GazePointLeftX', 'GazePointLeftY', 
                 'GazePointRightX', 'GazePointRightY',
                 'DistanceLeft', 'DistanceRight',
                 'PupilLeft', 'PupilRight']

missing = [col for col in required_cols if col not in df.columns]
if missing:
    print(f"⚠️  Missing columns: {missing}")
    print(f"Available columns: {list(df.columns)}")
else:
    print("✅ All required columns present!")
```

## 🔧 Phase 2: Data Processing Script

Once you understand your data, create `scripts/prepare_data.py`:

```python
"""
Convert raw eye tracking data to processed format for VTNet
Run: python scripts/prepare_data.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

# Configuration
RAW_DATA_DIR = Path("data/raw")  # Where your raw files are
PROCESSED_DIR = Path("data/processed")
TASKS = ['pupil_calibration', 'cookie_theft', 'reading']
MAX_SEQUENCE_LENGTH = 3000

def process_sequence(df, max_length=3000):
    """
    Convert raw eye tracking CSV to processed sequence
    
    Returns:
        numpy array of shape (3000, 6) with features:
        [GazeX_avg, GazeY_avg, DistanceLeft, DistanceRight, PupilLeft, PupilRight]
    """
    # Average left and right gaze
    df['GazeX'] = (df['GazePointLeftX'] + df['GazePointRightX']) / 2
    df['GazeY'] = (df['GazePointLeftY'] + df['GazePointRightY']) / 2
    
    # Filter out invalid gaze points (where gaze is 0)
    df_valid = df[df['GazeX'] > 0].copy()
    
    if len(df_valid) == 0:
        # If no valid data, return zeros
        return np.zeros((max_length, 6))
    
    # Extract features
    features = df_valid[['GazeX', 'GazeY', 
                         'DistanceLeft', 'DistanceRight',
                         'PupilLeft', 'PupilRight']].values
    
    # Handle NaN values
    features = np.nan_to_num(features, nan=0.0)
    
    # Pad or truncate to max_length
    if len(features) > max_length:
        # Take last max_length samples
        features = features[-max_length:]
    else:
        # Pad with zeros at the beginning
        pad_length = max_length - len(features)
        features = np.vstack([
            np.zeros((pad_length, 6)),
            features
        ])
    
    return features

def process_all_data():
    """Process all tasks and save"""
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    for task in TASKS:
        print(f"\n{'='*50}")
        print(f"Processing task: {task}")
        print(f"{'='*50}")
        
        # Find all files for this task
        # TODO: Adjust glob pattern based on your file naming
        task_dir = RAW_DATA_DIR / task
        files = list(task_dir.glob("*.csv"))  # or *.txt, *.xlsx, etc
        
        print(f"Found {len(files)} files")
        
        # Process each file
        for file_path in tqdm(files, desc=f"Processing {task}"):
            try:
                # Load raw data
                df = pd.read_csv(file_path)  # adjust based on file type
                
                # Process sequence
                sequence = process_sequence(df, MAX_SEQUENCE_LENGTH)
                
                # Determine label from filename or directory
                # Adjust this based on your folder structure
                label = 1 if 'patient' in str(file_path) else 0
                
                # Extract subject ID from filename
                subject_id = file_path.stem
                
                # Save as compressed numpy
                output_path = PROCESSED_DIR / task / f"{subject_id}.npz"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                np.savez_compressed(
                    output_path,
                    sequence=sequence,
                    label=label,
                    subject_id=subject_id,
                    task=task
                )
                
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                continue
        
        print(f"✅ Completed {task}")
    
    print("\n✅ All tasks processed!")

if __name__ == '__main__':
    process_all_data()
```

## ✅ Validation Steps

Before moving to modeling:

```python
# In notebook: 02_validate_processed.ipynb

import numpy as np
from pathlib import Path

# Load a processed file
processed_file = Path("data/processed/pupil_calibration/some_subject.npz")
data = np.load(processed_file)

print("Keys:", data.files)
print("Sequence shape:", data['sequence'].shape)  # Should be (3000, 6)
print("Label:", data['label'])  # Should be 0 or 1
print("Subject ID:", data['subject_id'])

# Check for NaN or invalid values
sequence = data['sequence']
print(f"Any NaN? {np.any(np.isnan(sequence))}")
print(f"Any Inf? {np.any(np.isinf(sequence))}")
print(f"Min: {sequence.min()}, Max: {sequence.max()}")

# Visualize
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 4))
for i, feature_name in enumerate(['GazeX', 'GazeY', 'DistL', 'DistR', 'PupilL', 'PupilR']):
    plt.subplot(2, 3, i+1)
    plt.plot(sequence[:, i])
    plt.title(feature_name)
    plt.xlabel('Time')
plt.tight_layout()
plt.show()
```

## 🎯 Next Steps

Once data processing works:

1. ✅ Verify you have processed files for all subjects and tasks
2. ✅ Implement `VTNetDataset` class (see MODERNIZATION_PLAN.md)
3. ✅ Implement `VTNet` model (see MODERNIZATION_PLAN.md)
4. ✅ Test training on small subset
5. ✅ Implement full cross-validation
6. ✅ Run experiments

## 🆘 Common Issues

### "CUDA out of memory"
```python
# Reduce batch size
batch_size = 16  # or 8
```

### "Can't find raw data files"
```bash
# Check your path
ls -la data/raw/pupil_calibration/
# Adjust RAW_DATA_DIR in scripts
```

### "Different column names in CSV"
```python
# Print actual columns
df = pd.read_csv('your_file.csv')
print(df.columns.tolist())
# Map to expected names
df = df.rename(columns={
    'old_name': 'GazePointLeftX',
    # ... etc
})
```

## 📚 Learning Resources

- [PyTorch Tutorial](https://pytorch.org/tutorials/)
- [Modern PyTorch Patterns](https://pytorch.org/blog/pytorch-2.0-release/)
- Old VTNet paper (for architecture reference)

## 💡 Pro Tips

1. **Start small**: Test with 10 samples before processing all data
2. **Visualize everything**: Plot raw data, processed data, model outputs
3. **Version control**: Git commit after each working phase
4. **Document**: Keep notes on what works/doesn't work
5. **Save checkpoints**: Save models frequently during training

Good luck! The modernization will be worth it. 🚀



