# download_model.py
from modelscope import snapshot_download
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="qwen/Qwen3-8B")
    parser.add_argument("--local_dir", type=str, default="./models/Qwen3-8B")
    args = parser.parse_args()

    print(f"正在下载 {args.model_id} 到 {args.local_dir} ...")
    snapshot_download(
        args.model_id,
        local_files_only=False,
        cache_dir=args.local_dir,
        revision='master'
    )
    print("✅ 下载完成！")