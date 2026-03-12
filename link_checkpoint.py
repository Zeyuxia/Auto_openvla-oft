
import os
from pathlib import Path

# Config
SOURCE_SNAPSHOT = Path(os.path.expanduser("~/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/6d0231af0e48c5985f1ff86908f4674b84bc049b"))
DEST_DIR = Path("checkpoints/openvla-7b-oft-finetuned-libero-spatial")

def link_checkpoint():
    if not SOURCE_SNAPSHOT.exists():
        print(f"Error: Source {SOURCE_SNAPSHOT} does not exist!")
        return

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Linking from {SOURCE_SNAPSHOT} to {DEST_DIR}...")
    
    for item in SOURCE_SNAPSHOT.iterdir():
        dest_path = DEST_DIR / item.name
        
        # Resolve the absolute path of the source file (dereference HF symlinks)
        real_source = item.resolve()
        
        if dest_path.exists() or dest_path.is_symlink():
            dest_path.unlink()
            
        # Create a symlink to the absolute path of the blob
        # This takes 0 disk space but makes the file accessible
        print(f"Linking {item.name}")
        os.symlink(real_source, dest_path)

    print("Done linking files.")
    # List created files
    print("Created files:")
    for item in DEST_DIR.iterdir():
        print(f"  {item.name} -> {item.resolve()}")

if __name__ == "__main__":
    link_checkpoint()
