#!/usr/bin/env python3
"""
Fix NumPy compatibility issue with IsaacGym.

IsaacGym uses deprecated np.float which was removed in NumPy 1.20+.
This script fixes the issue by replacing np.float with float.
"""

import os
import re
import glob

def fix_numpy_compatibility():
    """Fix NumPy compatibility in IsaacGym files."""
    
    # Find torch_utils.py in isaacgym directory
    project_root = os.path.dirname(os.path.abspath(__file__))
    isaacgym_path = os.path.join(project_root, "isaacgym", "python", "isaacgym")
    
    if not os.path.exists(isaacgym_path):
        print(f"Warning: IsaacGym directory not found at {isaacgym_path}")
        print("Please ensure IsaacGym is extracted in the project root directory.")
        return False
    
    # Find all Python files that might use np.float
    python_files = []
    for root, dirs, files in os.walk(isaacgym_path):
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))
    
    if not python_files:
        print(f"Warning: No Python files found in {isaacgym_path}")
        return False
    
    fixed_count = 0
    total_replacements = 0
    
    for file_path in python_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original_content = content
            
            # Replace np.float with float
            # Match patterns like: np.float, np.float32, np.float64
            # But be careful not to replace things like np.float32(5) -> float32(5) (wrong)
            # We want: np.float -> float, but np.float32 -> np.float32 (keep)
            
            # Pattern 1: np.float (standalone or in type hints)
            content = re.sub(r'\bnp\.float\b', 'float', content)
            
            # Count replacements
            replacements = len(re.findall(r'\bnp\.float\b', original_content))
            
            if content != original_content:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                fixed_count += 1
                total_replacements += replacements
                print(f"Fixed: {file_path} ({replacements} replacements)")
        
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    if fixed_count > 0:
        print(f"\n✓ Fixed {total_replacements} occurrences in {fixed_count} files")
        return True
    else:
        print("\n✓ No np.float issues found (or already fixed)")
        return True

if __name__ == "__main__":
    print("Fixing NumPy compatibility issues in IsaacGym...")
    print("=" * 60)
    
    success = fix_numpy_compatibility()
    
    print("=" * 60)
    if success:
        print("NumPy compatibility fix completed successfully!")
        print("\nYou can now run the training script.")
    else:
        print("Warning: Fix may not have been applied.")
        print("Please check that IsaacGym is properly installed.")
