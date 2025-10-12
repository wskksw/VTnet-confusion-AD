#!/usr/bin/env python3
"""
Test script to verify your environment is set up correctly
Run: python test_setup.py
"""

import sys
from pathlib import Path

def test_imports():
    """Test that all required packages are available"""
    print("\n" + "="*60)
    print("Testing Package Imports")
    print("="*60)
    
    packages = [
        ('numpy', 'np'),
        ('pandas', 'pd'),
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('sklearn', 'sklearn'),
        ('PIL', 'PIL'),
        ('matplotlib', 'matplotlib'),
    ]
    
    failed = []
    for package, alias in packages:
        try:
            __import__(package)
            version = __import__(package).__version__
            print(f"✅ {package:15s} v{version}")
        except ImportError as e:
            print(f"❌ {package:15s} MISSING")
            failed.append(package)
    
    if failed:
        print(f"\n❌ Failed imports: {', '.join(failed)}")
        print("Run: conda env create -f environment_modern.yml")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def test_pytorch():
    """Test PyTorch and CUDA availability"""
    print("\n" + "="*60)
    print("Testing PyTorch & CUDA")
    print("="*60)
    
    import torch
    
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
        
        # Test GPU computation
        try:
            x = torch.randn(100, 100).cuda()
            y = torch.matmul(x, x)
            print("\n✅ GPU computation test passed!")
        except Exception as e:
            print(f"\n❌ GPU computation test failed: {e}")
            return False
    else:
        print("\n⚠️  No GPU detected. Training will be VERY slow on CPU.")
        print("    Consider using a machine with GPU.")
    
    return True

def test_directory_structure():
    """Test that project directories exist"""
    print("\n" + "="*60)
    print("Testing Directory Structure")
    print("="*60)
    
    required_dirs = [
        'data/raw',
        'data/processed',
        'data/splits',
        'models',
        'logs',
        'notebooks',
        'scripts',
    ]
    
    missing = []
    for dir_path in required_dirs:
        full_path = Path(dir_path)
        if full_path.exists():
            print(f"✅ {dir_path}")
        else:
            print(f"❌ {dir_path} (missing)")
            missing.append(dir_path)
    
    if missing:
        print(f"\n⚠️  Missing directories. Create them with:")
        print(f"    mkdir -p {' '.join(missing)}")
        return False
    else:
        print("\n✅ All directories exist!")
        return True

def test_simple_model():
    """Test creating a simple model"""
    print("\n" + "="*60)
    print("Testing Simple Model Creation")
    print("="*60)
    
    import torch
    import torch.nn as nn
    
    try:
        # Create a tiny version of VTNet
        class TinyVTNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.cnn = nn.Sequential(
                    nn.Conv2d(1, 4, kernel_size=3),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten()
                )
                self.rnn = nn.GRU(6, 16, batch_first=True)
                self.fc = nn.Linear(16 + 4, 2)
            
            def forward(self, img, seq):
                cnn_feat = self.cnn(img)
                rnn_out, _ = self.rnn(seq)
                rnn_feat = rnn_out[:, -1, :]
                combined = torch.cat([cnn_feat, rnn_feat], dim=1)
                return self.fc(combined)
        
        # Create model
        model = TinyVTNet()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Test forward pass
        batch_size = 4
        img = torch.randn(batch_size, 1, 32, 32).to(device)
        seq = torch.randn(batch_size, 100, 6).to(device)
        
        output = model(img, seq)
        
        print(f"Input shapes: img={img.shape}, seq={seq.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Output device: {output.device}")
        
        assert output.shape == (batch_size, 2), f"Expected shape (4, 2), got {output.shape}"
        
        print("\n✅ Model creation and forward pass successful!")
        return True
        
    except Exception as e:
        print(f"\n❌ Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def print_next_steps():
    """Print guidance on next steps"""
    print("\n" + "="*60)
    print("Next Steps")
    print("="*60)
    print("""
1. 📊 Explore your raw data:
   - Open notebooks/01_explore_data.ipynb
   - Understand what columns and format you have
   
2. 🔧 Process the data:
   - Customize scripts/prepare_data.py for your data format
   - Run: python scripts/prepare_data.py
   
3. ✅ Validate processed data:
   - Open notebooks/02_validate_processed.ipynb
   - Check shapes, distributions, visualizations
   
4. 🤖 Build the model:
   - Implement VTNet in scripts/model.py
   - Test with scripts/test_model.py
   
5. 🚀 Train:
   - Start with scripts/train.py
   - Monitor with tensorboard

📚 See QUICKSTART.md for detailed instructions!
""")

def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("VTNet Environment Setup Test")
    print("="*60)
    print(f"Python version: {sys.version}")
    print(f"Working directory: {Path.cwd()}")
    
    tests = [
        ("Package imports", test_imports),
        ("PyTorch & CUDA", test_pytorch),
        ("Directory structure", test_directory_structure),
        ("Simple model", test_simple_model),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ {name} test crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n🎉 All tests passed! You're ready to start.")
        print_next_steps()
        return 0
    else:
        print("\n⚠️  Some tests failed. Fix the issues above before proceeding.")
        return 1

if __name__ == '__main__':
    sys.exit(main())



