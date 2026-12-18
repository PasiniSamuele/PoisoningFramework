#!/usr/bin/env python3
"""
Script to copy detection_results.json files from folders with '06' to corresponding folders with '10'.
Specifically targets: record/*/attack_poisoned/defense/feature/detection_results.json
"""

import os
import shutil
from pathlib import Path


def copy_detection_results(base_dir="record"):
    """
    Copy detection_results.json from '06' folders to '10' folders.
    
    Args:
        base_dir: Base directory to search (default: "record")
    """
    base_path = Path(base_dir)
    
    if not base_path.exists():
        print(f"Error: Base directory '{base_dir}' does not exist")
        return
    
    # Find all source directories with pattern */06/attack_poisoned/defense/feature
    pattern = "**/gtsrb/06/attack_poisoned/defense/feature"
    source_dirs = list(base_path.glob(pattern))
    
    if not source_dirs:
        print(f"No source directories found matching pattern: {pattern}")
        return
    
    print(f"Found {len(source_dirs)} source directory(ies)")
    
    copied_count = 0
    skipped_count = 0
    error_count = 0
    
    for source_dir in source_dirs:
        # Construct target directory by replacing '06' with '10'
        source_str = str(source_dir)
        target_str = source_str.replace("/06/", "/10/")
        target_dir = Path(target_str)
        
        # Source file
        source_file = source_dir / "detection_results.json"
        
        if not source_file.exists():
            print(f"  ⚠ Skipping {source_dir} - detection_results.json not found")
            skipped_count += 1
            continue
        
        # Target file
        target_file = target_dir / "detection_results.json"
        
        # Create target directory if it doesn't exist
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy the file
            shutil.copy2(source_file, target_file)
            print(f"  ✓ Copied: {source_file} -> {target_file}")
            copied_count += 1
            
        except Exception as e:
            print(f"  ✗ Error copying {source_file}: {e}")
            error_count += 1
    
    # Summary
    print("\n" + "="*60)
    print("Summary:")
    print(f"  Successfully copied: {copied_count}")
    print(f"  Skipped (missing source): {skipped_count}")
    print(f"  Errors: {error_count}")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Copy detection_results.json from '06' folders to '10' folders"
    )
    parser.add_argument(
        "--base-dir",
        default="record",
        help="Base directory to search (default: record)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be copied without actually copying"
    )
    
    args = parser.parse_args()
    
    if args.dry_run:
        print("DRY RUN MODE - No files will be copied\n")
        # For dry run, we'll just list what would be copied
        base_path = Path(args.base_dir)
        pattern = "**/gtsrb/06/attack_poisoned/defense/feature"
        source_dirs = list(base_path.glob(pattern))
        
        for source_dir in source_dirs:
            source_file = source_dir / "detection_results.json"
            target_str = str(source_dir).replace("/06/", "/10/")
            target_file = Path(target_str) / "detection_results.json"
            
            if source_file.exists():
                print(f"Would copy: {source_file} -> {target_file}")
            else:
                print(f"Would skip: {source_file} (not found)")
    else:
        copy_detection_results(args.base_dir)
