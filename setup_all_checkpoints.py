import os
from pathlib import Path

# 强制禁用 hf_transfer，避免环境中没有安装该库导致报错
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from huggingface_hub import snapshot_download

# 定义需要下载和配置的模型列表
# 这些是 OpenVLA 在 Libero 不同任务集上微调的模型
MODELS = [
    "moojink/openvla-7b-oft-finetuned-libero-spatial",  # 已有
    "moojink/openvla-7b-oft-finetuned-libero-object",  # 需下载
    "moojink/openvla-7b-oft-finetuned-libero-goal",    # 需下载
    "moojink/openvla-7b-oft-finetuned-libero-10",      # 需下载
]

CHECKPOINT_ROOT = Path("checkpoints")

def setup_model(model_id):
    print(f"\nProcessing {model_id}...")
    
    # 1. 确保模型已下载到 Hugging Face 缓存
    # snapshot_download 会智能处理：如果已存在则只检查更新，如果不存在则下载
    print("  ⏳ Checking/Downloading from Hugging Face Hub...")
    try:
        cache_path = snapshot_download(repo_id=model_id) 
        source_path = Path(cache_path)
        print(f"  ✅ Cache ready at: {source_path}")
    except Exception as e:
        print(f"  ❌ Failed to download {model_id}. Check internet or model name.\n  Error: {e}")
        return

    # 2. 创建本地 checkpionts 目录
    model_name = model_id.split("/")[-1] # e.g. "openvla-7b-oft-finetuned-libero-object"
    dest_dir = CHECKPOINT_ROOT / model_name
    
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  🔗 Linking to local directory: {dest_dir}")

    # 3. 创建软链接 (Symlinks)
    # 这样可以在 checkpoints 目录看到文件，但实际指向缓存，不占双倍空间
    link_count = 0
    for item in source_path.iterdir():
        if item.name.startswith("."): continue # 跳过隐藏文件
        
        target_link = dest_dir / item.name
        
        # 如果链接已存在，先删除，确保指向最新
        if target_link.is_symlink() or target_link.exists():
            target_link.unlink()
            
        # 获取缓存中文件的绝对路径 (dereference 缓存本身的链接)
        real_source = item.readlink() if item.is_symlink() else item.resolve()
        
        # 创建链接
        os.symlink(real_source, target_link)
        link_count += 1
        
    print(f"  🎉 Successfully linked {link_count} files for {model_name}")

if __name__ == "__main__":
    print(f"Target Checkpoint Root: {CHECKPOINT_ROOT.resolve()}")
    for model in MODELS:
        setup_model(model)
