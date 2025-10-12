# VTNet Data Structure Guide

## 📁 Data Location Overview

Based on exploration of your system, here's the complete data structure:

### **Raw Data** (✅ These exist! Use these for modernization!)

```
/ubc/cs/research/conati/hsriram/VTNet (Alzheimer's - ICMI 2023)/AD Dataset/
├── tasks_full/
│   ├── pupil_calibration/
│   │   └── modalities/
│   │       ├── raw/                           ← RAW CSV FILES HERE!
│   │       │   ├── 0_control/                ← Control group
│   │       │   │   ├── Gaze_HA-006.csv
│   │       │   │   ├── Gaze_HA-018.csv
│   │       │   │   └── ... (many more)
│   │       │   └── 1_patient/                ← Alzheimer's patients
│   │       │       ├── Gaze_EA-063.csv
│   │       │       ├── Gaze_EE-093.csv
│   │       │       └── ... (many more)
│   │       └── preprocessed/                  ← OLD PROCESSED DATA
│   │           ├── sequences/
│   │           │   └── eye_tracking/
│   │           │       └── augmented/         ← OLD PICKLE FILES (don't use)
│   │           │           ├── 0_control/
│   │           │           └── 1_patient/
│   │           └── images/
│   │               └── eye_tracking/
│   │                   └── scanpaths/
│   │                       └── augmented/     ← SCANPATH IMAGES
│   │                           ├── 0_control/
│   │                           └── 1_patient/
│   ├── cookie_theft/
│   │   └── modalities/
│   │       ├── raw/                           ← RAW CSV FILES HERE!
│   │       └── preprocessed/
│   └── reading/
│       └── modalities/
│           ├── raw/                           ← RAW CSV FILES HERE!
│           └── preprocessed/
│
├── tasks_1000/      (subset with 1000-timestep sequences)
└── tasks_2000/      (subset with 2000-timestep sequences)
```

### **Your Local Copy** (Created by training script)

```
/ubc/cs/home/k/kevinsk/projects/VTNet/
└── dataset/
    └── augmented/                              ← TEMPORARY LOCAL COPIES
        ├── train2_full/
        │   ├── control/                        ← OLD PICKLE FILES
        │   └── patient/
        ├── val2_full/
        └── test2_full/
```

## 🔍 What Each Data Type Contains

### 1. **Raw CSV Files** (✅ Use These!)

**Location**: `.../modalities/raw/0_control/` and `.../modalities/raw/1_patient/`

**Format**: CSV with 100+ columns from Tobii eye tracker

**Key Columns You Need**:
```
- GazePointLeftX (ADCSpx)     ← Left eye gaze X
- GazePointLeftY (ADCSpx)     ← Left eye gaze Y
- GazePointRightX (ADCSpx)    ← Right eye gaze X
- GazePointRightY (ADCSpx)    ← Right eye gaze Y
- DistanceLeft                ← Distance from screen (left eye)
- DistanceRight               ← Distance from screen (right eye)
- PupilLeft                   ← Left pupil diameter
- PupilRight                  ← Right pupil diameter
```

**Sample Data**:
```csv
GazePointLeftX,GazePointLeftY,GazePointRightX,GazePointRightY,DistanceLeft,DistanceRight,PupilLeft,PupilRight
1527.0,1432.0,,,604.89,,-1.0,,
1450.0,1668.0,,,604.85,,-1.0,,
1203.0,1525.0,,,604.84,,-1.0,,
1168.0,327.0,,,604.86,,-1.0,,
```

**File Naming**:
- `Gaze_HA-006.csv` ← Control subjects start with H
- `Gaze_EA-063.csv` ← Patient subjects start with E

### 2. **Old Preprocessed Pickle Files** (❌ Don't Use - Incompatible!)

**Location**: `.../preprocessed/sequences/eye_tracking/augmented/`

**Format**: Pandas DataFrame pickled with old pandas version

**Contains**: Already preprocessed sequences (averaged gaze, filtered, padded to 3000 timesteps)

**Problem**: Created with pandas <1.0 / Python <3.7 → **Can't be loaded** with modern Python!

### 3. **Scanpath Images**

**Location**: `.../preprocessed/images/eye_tracking/scanpaths/augmented/`

**Format**: PNG images (150x150 pixels)

**Contains**: Visualization of gaze paths

**Naming**: Same as CSV/pickle files but with `.png` extension

## 🎯 What "Augmented" Means

Looking at the code, **"augmented" does NOT mean data augmentation** (like flipping, rotating, etc.). 

It simply means:
1. ✅ **Preprocessed**: Raw CSV → Cleaned sequences
2. ✅ **Organized**: Files split into patient/control folders
3. ✅ **Padded**: Variable-length sequences → Fixed 3000 timesteps
4. ✅ **Feature Selected**: 100+ columns → 6 key features

The term is misleading - it's just their naming convention for "processed data."

## 📊 Data Statistics

### Tasks:
- **pupil_calibration**: Eye calibration task
- **cookie_theft**: Cookie Theft picture description task
- **reading**: Reading comprehension task

### Groups:
- **0_control**: Healthy control subjects (prefix: H)
- **1_patient**: Alzheimer's disease patients (prefix: E)

### Approximate Counts (per task):
- Controls: ~140 subjects
- Patients: ~60 subjects
- Total: ~200 subjects per task

### Sequence Characteristics:
- Original: Variable length (hundreds to thousands of samples)
- Processed: Fixed 3000 timesteps (padded with zeros at start)
- Features: 6 (GazeX_avg, GazeY_avg, DistL, DistR, PupilL, PupilR)

## 🚀 For Your Modernization

### ✅ What to Use:

1. **Raw CSV files from**:
   ```
   /ubc/cs/research/conati/hsriram/VTNet (Alzheimer's - ICMI 2023)/AD Dataset/tasks_full/*/modalities/raw/
   ```

2. **Scanpath images from**:
   ```
   /ubc/cs/research/conati/hsriram/VTNet (Alzheimer's - ICMI 2023)/AD Dataset/tasks_full/*/modalities/preprocessed/images/eye_tracking/scanpaths/augmented/
   ```

### ❌ What to Ignore:

1. Old pickle files in `.../preprocessed/sequences/`
2. Your local `dataset/augmented/` (these are temp files created during training)

### 📋 Processing Steps to Recreate:

```python
# For each raw CSV file:

# 1. Load CSV
df = pd.read_csv('Gaze_HA-006.csv')

# 2. Average left/right gaze
df['GazeX'] = (df['GazePointLeftX'] + df['GazePointRightX']) / 2
df['GazeY'] = (df['GazePointLeftY'] + df['GazePointRightY']) / 2

# 3. Filter invalid points (where gaze is 0 or NaN)
df = df[df['GazeX'] > 0].copy()

# 4. Select 6 features
features = df[['GazeX', 'GazeY', 'DistanceLeft', 
               'DistanceRight', 'PupilLeft', 'PupilRight']].values

# 5. Pad to 3000 timesteps
if len(features) < 3000:
    pad = np.zeros((3000 - len(features), 6))
    features = np.vstack([pad, features])
elif len(features) > 3000:
    features = features[-3000:]  # Take last 3000

# 6. Save as modern format
np.savez_compressed('processed/subject.npz', 
                   sequence=features,
                   label=label,  # 0=control, 1=patient
                   subject_id=subject_id)
```

## 🗂️ Recommended Modern Structure

Create this for your modernization:

```
~/projects/VTNet/
├── data/
│   ├── raw/                              ← COPY CSV FILES HERE
│   │   ├── pupil_calibration/
│   │   │   ├── control/
│   │   │   └── patient/
│   │   ├── cookie_theft/
│   │   │   ├── control/
│   │   │   └── patient/
│   │   └── reading/
│   │       ├── control/
│   │       └── patient/
│   │
│   ├── scanpaths/                        ← COPY PNG FILES HERE
│   │   ├── pupil_calibration/
│   │   ├── cookie_theft/
│   │   └── reading/
│   │
│   ├── processed/                        ← YOUR NEW PROCESSED FILES
│   │   ├── pupil_calibration/
│   │   ├── cookie_theft/
│   │   └── reading/
│   │
│   └── splits/                           ← CV FOLD DEFINITIONS
│       ├── pupil_calibration_folds.json
│       ├── cookie_theft_folds.json
│       └── reading_folds.json
│
├── models/                               ← TRAINED MODELS
├── logs/                                 ← TRAINING LOGS
├── notebooks/                            ← JUPYTER NOTEBOOKS
└── scripts/                              ← PYTHON SCRIPTS
```

## 🔧 Quick Copy Commands

To copy raw data to your local project:

```bash
# Navigate to your project
cd ~/projects/VTNet

# Create directories
mkdir -p data/raw/{pupil_calibration,cookie_theft,reading}/{control,patient}
mkdir -p data/scanpaths/{pupil_calibration,cookie_theft,reading}/{control,patient}

# Copy raw CSV files
DATASET="/ubc/cs/research/conati/hsriram/VTNet (Alzheimer's - ICMI 2023)/AD Dataset"

# Pupil calibration
cp "$DATASET/tasks_full/pupil_calibration/modalities/raw/0_control/"*.csv \
   data/raw/pupil_calibration/control/
cp "$DATASET/tasks_full/pupil_calibration/modalities/raw/1_patient/"*.csv \
   data/raw/pupil_calibration/patient/

# Cookie theft
cp "$DATASET/tasks_full/cookie_theft/modalities/raw/0_control/"*.csv \
   data/raw/cookie_theft/control/
cp "$DATASET/tasks_full/cookie_theft/modalities/raw/1_patient/"*.csv \
   data/raw/cookie_theft/patient/

# Reading
cp "$DATASET/tasks_full/reading/modalities/raw/0_control/"*.csv \
   data/raw/reading/control/
cp "$DATASET/tasks_full/reading/modalities/raw/1_patient/"*.csv \
   data/raw/reading/patient/

# Copy scanpath images (optional - you can generate these yourself)
cp "$DATASET/tasks_full/pupil_calibration/modalities/preprocessed/images/eye_tracking/scanpaths/augmented/0_control/"*.png \
   data/scanpaths/pupil_calibration/control/
# ... repeat for other tasks
```

## 💡 Key Insights

1. ✅ **You have all the raw data you need!**
2. ❌ **The "augmented" pickle files are unusable** (old pandas format)
3. ✅ **The processing is simple** (average, filter, pad - not complex augmentation)
4. ✅ **Scanpath images are already generated** (can reuse or regenerate)
5. ✅ **Clear subject IDs** make it easy to split data

## 📝 Next Steps

1. Copy raw CSV files to your local project
2. Write exploration notebook (see QUICKSTART.md)
3. Implement `prepare_data.py` to process CSVs → .npz
4. Build modern VTNet model
5. Train and evaluate

You have everything you need! 🎉

