import os
import shutil
from pathlib import Path

def reorganize_dataset():
    # Define paths
    base_dir = Path('.')
    dataset_dir = base_dir / 'dataset'
    dataset2_dir = base_dir / 'dataset2'
    
    # Create new directory structure
    human_dest = dataset2_dir / 'humantest1'
    voicemail_dest = dataset2_dir / 'voicemailtest1'
    
    # Ensure destination directories exist
    human_dest.mkdir(parents=True, exist_ok=True)
    voicemail_dest.mkdir(parents=True, exist_ok=True)
    
    # Process human files
    human_src = dataset_dir / 'human'
    if human_src.exists():
        human_files = list(human_src.glob('*.*'))
        for i, file_path in enumerate(human_files, 1):
            if file_path.suffix.lower() in ['.wav', '.mp3']:
                new_name = f"human{i}{file_path.suffix}"
                dest_path = human_dest / new_name
                shutil.copy2(file_path, dest_path)
                print(f"Copied {file_path.name} -> {dest_path}")
    
    # Process voicemail files
    voicemail_src = dataset_dir / 'voicemail'
    if voicemail_src.exists():
        voicemail_files = list(voicemail_src.glob('*.*'))
        for i, file_path in enumerate(voicemail_files, 1):
            if file_path.suffix.lower() in ['.wav', '.mp3']:
                new_name = f"voicemail{i}{file_path.suffix}"
                dest_path = voicemail_dest / new_name
                shutil.copy2(file_path, dest_path)
                print(f"Copied {file_path.name} -> {dest_path}")
    
    print("\nReorganization complete!")
    print(f"Human files: {len(list(human_dest.glob('*.*')))}")
    print(f"Voicemail files: {len(list(voicemail_dest.glob('*.*')))}")

if __name__ == "__main__":
    print("Starting dataset reorganization...")
    reorganize_dataset()
