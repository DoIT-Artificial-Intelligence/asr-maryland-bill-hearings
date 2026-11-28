# /// script
# dependencies = ["huggingface_hub[hf_xet]>=0.30"]
# ///
"""Create the Hugging Face model repo and upload the model, ONNX files, card, and eval results.

usage: HF_TOKEN=... uv run ft/upload_hf.py
"""
from huggingface_hub import HfApi

REPO = "stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings"
api = HfApi()
api.create_repo(REPO, repo_type="model", exist_ok=True, private=False)
api.upload_file(path_or_fileobj="results/hf/README.md", path_in_repo="README.md", repo_id=REPO,
                commit_message="Add model card")
api.upload_folder(folder_path="results/onnx/int8-clean", path_in_repo="onnx", repo_id=REPO,
                  commit_message="Add int8 ONNX model for sherpa-onnx")
for f in ["results/hyp/parakeet-tdt-0.6b-v2-mdft.jsonl", "results/hyp/parakeet-tdt-0.6b-v2-mdft-onnx-int8-cpu.jsonl",
          "results/summary.md"]:
    api.upload_file(path_or_fileobj=f, path_in_repo="eval/" + f.split("/")[-1], repo_id=REPO,
                    commit_message="Add benchmark transcripts and scores")
api.upload_file(path_or_fileobj="results/parakeet-tdt-0.6b-v2-mdft.nemo",
                path_in_repo="parakeet-tdt-0.6b-v2-maryland-bill-hearings.nemo", repo_id=REPO,
                commit_message="Add fine-tuned NeMo model")
print("UPLOAD_DONE", f"https://huggingface.co/{REPO}")
print([f for f in api.list_repo_files(REPO)])
