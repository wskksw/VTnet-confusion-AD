# VTNet Modernization Project

## 📋 Overview

This is a **modernization** of the original VTNet codebase, which:
- Was written for Windows with Python <3.7 and pandas <1.0 (circa 2018)
- Had hardcoded Windows paths throughout
- Used deprecated dependencies that no longer work together

**The Decision**: Rather than fix dependency hell, we're **recreating the experiment** with:
- ✅ Modern Python 3.11 + PyTorch 2.x
- ✅ Local development with GPU for interactive debugging
- ✅ Clean code architecture following current best practices
- ✅ Processing from raw data (not the old pickled files)

## 🗂️ Files in This Directory

### Original Code (Reference Only - Don't Run!)
- `VTNet_full.ipynb` - Original notebook (Windows paths, old dependencies)
- `utils.py` - Original utilities
- `environment.yml` - Original environment (incompatible)
- `vtnet_*.err` - Previous failed runs showing dependency issues

### New Modernization Files (Use These!)
- **`MODERNIZATION_PLAN.md`** - Complete strategy and code templates
- **`QUICKSTART.md`** - Step-by-step getting started guide
- **`environment_modern.yml`** - Modern environment specification
- **`test_setup.py`** - Verify your setup is working
- **`README_MODERNIZATION.md`** - This file

## 🚀 Quick Start (30 seconds)

```bash
# 1. Create modern environment
cd ~/projects/VTNet
conda env create -f environment_modern.yml
conda activate vtnet_modern

# 2. Create directory structure
mkdir -p data/{raw,processed,splits} models logs notebooks scripts

# 3. Test everything works
python test_setup.py

# 4. Read the guides
cat QUICKSTART.md
```

## 📚 Documentation Flow

Read in this order:

1. **This file (README_MODERNIZATION.md)** - You are here! Overview and context.
2. **QUICKSTART.md** - Hands-on guide to get started today
3. **MODERNIZATION_PLAN.md** - Detailed architecture and full code examples

## ⚙️ Why Local Development First?

**Cluster challenges:**
- ❌ No interactive sessions available
- ❌ Can't debug - must submit job, wait, check .err file, repeat
- ❌ Old pickled data incompatible with any reasonable Python/pandas version
- ❌ Dependency conflicts with cluster environment

**Local development benefits:**
- ✅ Interactive debugging in Jupyter or Python
- ✅ See errors immediately and fix them
- ✅ Modern stable dependencies
- ✅ Iterate quickly
- ✅ Once working, easy to transfer to cluster

## 🎯 Project Goals

Recreate the VTNet experiments:

### Tasks
1. Pupil calibration
2. Cookie theft  
3. Reading

### Model
- Hybrid CNN (scan paths) + GRU (time series)
- Input: eye tracking data (6 features: GazeX, GazeY, DistL, DistR, PupilL, PupilR)
- Output: Binary classification (Alzheimer's patient vs. control)

### Evaluation
- 10-fold cross-validation
- Metrics: Sensitivity, Specificity, AUC
- Compare with original paper results

## 📊 Data Processing Pipeline

```
Raw Eye Tracking Data (CSV/Excel/MATLAB)
    ↓
[1_prepare_data.py]  ← You write this based on your data format
    ↓
Processed .npz files (sequence + label)
    ↓
[VTNetDataset class]  ← PyTorch Dataset
    ↓
[DataLoader]
    ↓
[VTNet model]
    ↓
Training & Evaluation
```

## 🔬 Development Phases

### Phase 1: Data (Week 1) 🟢 START HERE
- [ ] Explore raw data format
- [ ] Write `prepare_data.py` 
- [ ] Validate processed files
- [ ] Visualize samples

### Phase 2: Model (Week 2)
- [ ] Implement `VTNetDataset`
- [ ] Implement `VTNet` model
- [ ] Test forward pass
- [ ] Small training run (10 samples)

### Phase 3: Training (Week 2-3)
- [ ] Full training script
- [ ] Implement cross-validation
- [ ] Run experiments on all tasks
- [ ] Compare with paper results

### Phase 4: Transfer to Cluster (Optional)
- [ ] Package as clean scripts
- [ ] Test on cluster with subset
- [ ] Scale up

## 📦 What's Included

### Code Templates (in MODERNIZATION_PLAN.md)
- Modern `VTNet` model class
- `VTNetDataset` PyTorch dataset
- Data preprocessing function
- Training loop with validation
- Cross-validation structure

### Tools
- `test_setup.py` - Environment verification
- `environment_modern.yml` - Conda environment spec

### Documentation
- Architecture explanation
- Common issues and solutions
- Learning resources

## 🆘 Troubleshooting

### "I don't know my raw data format"
```bash
# Navigate to where raw data is stored
cd /path/to/raw/data

# List files
ls -lh

# Check file types
file *.* | head

# Try opening one
head -20 some_file.csv  # or .txt, .xlsx, etc
```

### "CUDA not available"
- Check: `nvidia-smi` in terminal
- Verify: PyTorch installed with correct CUDA version
- See: environment_modern.yml (adjust pytorch-cuda version)

### "Out of memory"
```python
# Reduce batch size
batch_size = 8  # instead of 32

# Or use gradient accumulation
accumulation_steps = 4
```

### "Different results than paper"
- ✅ Expected! Different:
  - Random seeds
  - PyTorch version (optimizations changed)
  - Data preprocessing details
- Focus on: Similar trends and relative performance

## 📈 Expected Timeline

- **Day 1**: Setup environment, explore data
- **Day 2-3**: Write data processing, validate
- **Day 4-5**: Implement model, test
- **Week 2**: Training experiments
- **Week 3**: Cross-validation, all tasks

## 🎓 Learning Resources

### PyTorch
- [Official Tutorials](https://pytorch.org/tutorials/)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) (optional: higher-level API)

### Eye Tracking
- Original VTNet paper (for architecture reference)
- Dataset documentation

### Best Practices
- [PyTorch Best Practices](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- [Debugging Deep Learning](https://karpathy.github.io/2019/04/25/recipe/)

## 💡 Tips for Success

1. **Start Small**: Test with 10 samples before processing everything
2. **Visualize Everything**: Plot data at every step
3. **Save Often**: Checkpoint models during training
4. **Version Control**: Git commit after each working phase
5. **Ask Questions**: Document what you try and what works

## 🤝 Getting Help

If stuck:
1. Check `test_setup.py` output for environment issues
2. Review QUICKSTART.md for step-by-step guidance
3. See MODERNIZATION_PLAN.md for code examples
4. Check error messages carefully (Google specific errors)

## 📝 Progress Tracking

Use this checklist:

```markdown
## Setup
- [ ] Environment created and tested
- [ ] Directory structure created
- [ ] Raw data located and explored

## Data Processing  
- [ ] Understand raw data format
- [ ] prepare_data.py written
- [ ] Sample files processed
- [ ] Validation notebook created

## Model Implementation
- [ ] VTNetDataset class
- [ ] VTNet model class  
- [ ] Training script skeleton
- [ ] Test on tiny dataset

## Experiments
- [ ] Pupil calibration training
- [ ] Cookie theft training
- [ ] Reading training
- [ ] Cross-validation implemented
- [ ] Results compared with paper

## Documentation
- [ ] Code commented
- [ ] Results documented
- [ ] Lessons learned noted
```

## 🎉 Success Criteria

You'll know it's working when:
- ✅ `test_setup.py` passes all tests
- ✅ Can load and visualize processed data
- ✅ Model trains without errors
- ✅ Validation loss decreases
- ✅ Test metrics are reasonable (>60% accuracy)
- ✅ Results are reproducible

## 🚦 Status

```
🟢 Environment specification ready
🟢 Documentation complete  
🟡 Awaiting data exploration (your next step!)
⚪ Data processing pending
⚪ Model implementation pending
⚪ Training pending
⚪ Experiments pending
```

---

**Ready to start?** Run:
```bash
conda activate vtnet_modern
python test_setup.py
jupyter lab  # Then open notebooks/
```

Good luck! 🚀



