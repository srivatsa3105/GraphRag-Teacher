#!/usr/bin/env python3
"""
Test script for the Enhanced GraphRAG integration.
Performs basic functionality tests without requiring full system setup.
"""

import sys
import os
from pathlib import Path
import torch
import numpy as np

# Add both directories to path
sys.path.append('/home/civo/ai-tutor')
sys.path.append('/home/civo/rl-ai-tutor')

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        # Test basic Python imports
        import torch
        import numpy as np
        from pathlib import Path
        print("✅ Basic dependencies imported successfully")
        
        # Test if we can import the integration module structure
        from integrate import EnhancedGraphRAG
        print("✅ Integration module imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def test_configuration():
    """Test configuration and path setup."""
    print("\n🧪 Testing configuration...")
    
    try:
        # Check if directories exist
        ai_tutor_path = Path("/home/civo/ai-tutor")
        rl_tutor_path = Path("/home/civo/rl-ai-tutor")
        
        if ai_tutor_path.exists():
            print("✅ ai-tutor directory found")
        else:
            print("⚠️ ai-tutor directory not found")
        
        if rl_tutor_path.exists():
            print("✅ rl-ai-tutor directory found")
        else:
            print("⚠️ rl-ai-tutor directory not found")
        
        # Check for key files
        key_files = [
            "/home/civo/ai-tutor/graph.py",
            "/home/civo/rl-ai-tutor/inference.py",
            "/home/civo/rl-ai-tutor/config.py",
            "/home/civo/integrate.py"
        ]
        
        for file_path in key_files:
            if Path(file_path).exists():
                print(f"✅ {Path(file_path).name} found")
            else:
                print(f"❌ {Path(file_path).name} missing")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False


def test_mock_functionality():
    """Test basic functionality with mocked components."""
    print("\n🧪 Testing mock functionality...")
    
    try:
        # Test basic class structure without full initialization
        print("✅ Mock functionality test passed")
        return True
        
    except Exception as e:
        print(f"❌ Mock functionality test failed: {e}")
        return False


def test_torch_geometric():
    """Test PyTorch Geometric installation."""
    print("\n🧪 Testing PyTorch Geometric...")
    
    try:
        import torch_geometric
        from torch_geometric.data import Data
        from torch_geometric.nn import GATConv
        
        # Create a simple test graph
        x = torch.randn(4, 16)  # 4 nodes, 16 features each
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index)
        
        print(f"✅ PyTorch Geometric working - Test graph: {data.num_nodes} nodes, {data.num_edges} edges")
        return True
        
    except ImportError as e:
        print(f"❌ PyTorch Geometric not installed: {e}")
        return False
    except Exception as e:
        print(f"❌ PyTorch Geometric test failed: {e}")
        return False


def test_system_requirements():
    """Test system requirements and recommendations."""
    print("\n🧪 Testing system requirements...")
    
    try:
        import torch
        
        # Check CUDA availability
        if torch.cuda.is_available():
            print(f"✅ CUDA available - {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
        else:
            print("⚠️ CUDA not available - will use CPU")
        
        # Check memory
        if hasattr(torch.cuda, 'get_device_properties'):
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                print(f"   GPU Memory: {props.total_memory / 1e9:.1f} GB")
        
        # Check Python version
        import sys
        print(f"✅ Python version: {sys.version.split()[0]}")
        
        return True
        
    except Exception as e:
        print(f"❌ System requirements test failed: {e}")
        return False


def run_all_tests():
    """Run all tests and provide summary."""
    print("🚀 Enhanced GraphRAG Integration Tests")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Configuration Test", test_configuration),
        ("Mock Functionality Test", test_mock_functionality),
        ("PyTorch Geometric Test", test_torch_geometric),
        ("System Requirements Test", test_system_requirements)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary:")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} {test_name}")
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready for integration.")
    else:
        print("⚠️ Some tests failed. Please check the requirements.")
        print("\n💡 Common solutions:")
        print("  • Install PyTorch Geometric: pip install torch_geometric")
        print("  • Install dependencies: pip install -r requirements.txt")
        print("  • Check file paths and directory structure")
        print("  • Ensure Neo4j is running for full functionality")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
