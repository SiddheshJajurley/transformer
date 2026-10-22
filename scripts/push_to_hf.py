"""Deploy MiniRewrite frontend and weights directly to Hugging Face Spaces.

Usage:
    # 1. Interactive prompt for token:
    python scripts/push_to_hf.py

    # 2. Or pass token and custom repo name:
    python scripts/push_to_hf.py --token hf_... --repo-id username/minirewrite
"""

import argparse
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, get_token, login


def main():
    parser = argparse.ArgumentParser(description="Push MiniRewrite to Hugging Face Spaces")
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Target Space repo id, e.g. <username>/minirewrite (auto-detected if omitted)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face Write Token (from https://huggingface.co/settings/tokens)",
    )
    parser.add_argument(
        "--folder",
        type=str,
        default="minirewrite_model",
        help="Path to the self-contained deployment folder (default: minirewrite_model)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make the Space private (default is public so friends can use it)",
    )
    args = parser.parse_args()

    folder_path = Path(args.folder).resolve()
    if not folder_path.exists():
        print(f"Error: Folder '{folder_path}' does not exist.")
        sys.exit(1)

    # 1. Resolve token
    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    if not token:
        print("=" * 60)
        print("Hugging Face Authentication Required")
        print("=" * 60)
        print("1. Get a Write token at: https://huggingface.co/settings/tokens")
        try:
            token = input("Enter your Hugging Face write token (hf_...): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            sys.exit(1)

    if not token:
        print("Error: No Hugging Face token provided.")
        sys.exit(1)

    api = HfApi(token=token)

    # 2. Verify identity & resolve repo_id
    try:
        user_info = api.whoami(token=token)
        username = user_info["name"]
        print(f"Authenticated as Hugging Face user: {username}")
    except Exception as e:
        print(f"Authentication failed: {e}")
        print("Please ensure your token is valid and has Write permissions.")
        sys.exit(1)

    repo_id = args.repo_id
    if not repo_id:
        repo_id = f"{username}/minirewrite"

    print(f"Target Hugging Face Space: {repo_id}")
    print(f"Deploying files from: {folder_path}")

    # 3. Create Space if it doesn't exist
    try:
        print(f"Ensuring Space '{repo_id}' exists...")
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )
        print("Space repository confirmed.")
    except Exception as e:
        print(f"Note/Warning while creating Space: {e}")

    # 4. Upload files (handles Git LFS automatically for best.pt)
    print(f"Uploading files to Hugging Face Spaces (including best.pt 91MB via LFS)...")
    try:
        api.upload_folder(
            folder_path=str(folder_path),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy MiniRewrite Transformer Frontend & Weights",
        )
        print("\n" + "=" * 60)
        print("SUCCESS! Your model frontend is being built and deployed.")
        print(f"Live Space URL: https://huggingface.co/spaces/{repo_id}")
        print("=" * 60)
        print("In 1-2 minutes, Hugging Face will finish building the container and your friends can test it directly!")
    except Exception as e:
        print(f"Upload failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
