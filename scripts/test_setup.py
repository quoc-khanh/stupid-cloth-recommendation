#!/usr/bin/env python3
"""
Test the complete production setup.
"""
import os
import sys


def test_imports():
    """Test all modules can be imported."""
    print("Testing imports...")
    try:
        from src import dataset, model, training
        from backend import database, inference
        print("✅ All imports successful")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False


def test_data_files():
    """Check required data files exist."""
    print("\nTesting data files...")
    required = [
        'data/X_train_update.csv',
        'data/Y_train_CVw08PX.csv',
        'data/X_test_update.csv',
        'artifacts/embedding_db.pt'
    ]
    
    all_exist = True
    for f in required:
        exists = os.path.exists(f)
        status = "✅" if exists else "❌"
        print(f"{status} {f}")
        if not exists:
            all_exist = False
    
    return all_exist


def test_frontend():
    """Check frontend files."""
    print("\nTesting frontend...")
    frontend_files = [
        'frontend/index.html',
        'database/schema.sql',
        'docker-compose.yml'
    ]
    
    all_exist = True
    for f in frontend_files:
        exists = os.path.exists(f)
        status = "✅" if exists else "❌"
        print(f"{status} {f}")
        if not exists:
            all_exist = False
    
    return all_exist


def main():
    print("=" * 60)
    print("Production Setup Test")
    print("=" * 60)
    
    results = []
    results.append(("Imports", test_imports()))
    results.append(("Data Files", test_data_files()))
    results.append(("Frontend", test_frontend()))
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        print("\n✅ All tests passed! Ready for deployment.")
        print("\nNext steps:")
        print("1. python scripts/merge_data.py")
        print("2. docker-compose up -d")
        print("3. python database/ingest_data.py --data_csv data/all_products.csv --embedding_file artifacts/embedding_db.pt")
        print("4. Open http://localhost:3000")
        return 0
    else:
        print("\n❌ Some tests failed. Please fix the issues above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
