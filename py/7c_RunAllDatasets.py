# %% [markdown]
# # 7c. Run script 7b on several datasets, one after another, unattended
#
# Each dataset runs `7b_Llama3_CategoryFinetuning_Paraphrase_LocalRun.py` in its own Python process, so
# the GPU memory is fully released between datasets. For each dataset: fine-tune, upload the adapter to
# a private Hugging Face repo, test, sensitivity, paraphrase step, then its results zip and its log
# are downloaded to your computer as soon as it finishes. A failure in one dataset is logged and the
# runner moves on to the next.
#
# Before you start:
# - `7b_Llama3_CategoryFinetuning_Paraphrase_LocalRun.py` must be in the CategoryFinetuning folder on Drive.
# - A100 GPU with High-RAM, then Run all.
# - Keep this browser tab open until the end. If the browser asks whether to allow multiple
#   downloads from colab.research.google.com, choose Allow.
# - If the session disconnects, Run all again: datasets whose adapter is already on Hugging Face
#   skip training (generation and evaluation run again).

# %% [markdown]
# ## 0. Installation (same stack as script 7)

# %%
# %%capture
# import os, re
# if "COLAB_" not in "".join(os.environ.keys()):
#     !pip install unsloth
# else:
#     import torch; v = re.match(r'[\d]{1,}\.[\d]{1,}', str(torch.__version__)).group(0)
#     xformers = 'xformers==' + {'2.10':'0.0.34','2.9':'0.0.33.post1','2.8':'0.0.32.post2'}.get(v, "0.0.34")
#     !pip install sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" hf_transfer
#     !pip install --no-deps unsloth_zoo bitsandbytes accelerate {xformers} peft trl triton unsloth
# !pip install transformers==4.56.2
# !pip install --no-deps trl==0.22.2

# %% [markdown]
# ## 1. Configuration

# %%
RUN = ["SE16", "ACOS", "SE16_AR", "MABSA_AR", "MABSA_EN"]     # order of execution (longest last)

DATA_DIR = "/content/drive/MyDrive/CategoryFinetuning"
SCRIPT = DATA_DIR + "/7b_Llama3_CategoryFinetuning_Paraphrase_LocalRun.py"
OUT_ROOT = "/content/results"
MOCK = False             # CPU dry run with a fake model

import os
DATA_DIR = os.environ.get("CAT_DATA_DIR", DATA_DIR)
SCRIPT = os.environ.get("CAT_SCRIPT", SCRIPT)
OUT_ROOT = os.environ.get("CAT_OUT_ROOT", OUT_ROOT)
MOCK = os.environ.get("CAT_MOCK", str(MOCK)) == "True"

# %% [markdown]
# ## 2. Drive and Hugging Face token (done once here and passed to every dataset run)

# %%
import sys, time, json, subprocess
import pandas as pd

HF_TOKEN = ""
if not MOCK:
    from google.colab import drive, userdata, files
    drive.mount("/content/drive")
    HF_TOKEN = userdata.get("hf_key")
    from huggingface_hub import HfApi
    print("Hugging Face account:", HfApi(token=HF_TOKEN).whoami()["name"])
assert os.path.exists(SCRIPT), f"Upload 7b_Llama3_CategoryFinetuning_Paraphrase_LocalRun.py to {DATA_DIR}"
os.makedirs(os.path.join(OUT_ROOT, "logs"), exist_ok=True)

# %% [markdown]
# ## 3. Run all datasets

# %%
def download(path):
    if os.path.exists(path):
        print(f"  download: {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.1f} MB)")
        if not MOCK:
            files.download(path)
            time.sleep(5)          # give the browser time to start each download

status = []
for ds in RUN:
    log_path = os.path.join(OUT_ROOT, "logs", f"{ds}.log")
    env = dict(os.environ, CAT_DATASET=ds, CAT_DATA_DIR=DATA_DIR, CAT_OUT_ROOT=OUT_ROOT,
               CAT_MOCK=str(MOCK), CAT_SUBPROCESS="True", HF_TOKEN=HF_TOKEN,
               MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")   # less memory fragmentation
    print("=" * 90, f"\n{ds}: started {time.strftime('%H:%M')}")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, SCRIPT], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line); log.flush()
            print(line, end="")
        proc.wait()
    minutes = (time.time() - t0) / 60
    ok = proc.returncode == 0
    print(f"\n{ds}: {'finished' if ok else 'FAILED (exit code %d)' % proc.returncode} after {minutes:.0f} min")

    full = os.path.join(OUT_ROOT, f"{ds}_all_results.zip")
    main = os.path.join(OUT_ROOT, f"{ds}_main_results.zip")
    download(full if os.path.exists(full) else main)       # main results survive a paraphrase-step failure
    download(log_path)
    status.append({"dataset": ds, "ok": ok, "minutes": round(minutes),
                   "zip": os.path.basename(full if os.path.exists(full) else main) if os.path.exists(main) else "none"})
    pd.DataFrame(status).to_csv(os.path.join(OUT_ROOT, "run_status.csv"), index=False)

# %% [markdown]
# ## 4. Overview

# %%
print(pd.DataFrame(status).to_string(index=False))
download(os.path.join(OUT_ROOT, "run_status.csv"))
failed = [s["dataset"] for s in status if not s["ok"]]
print("\nAll datasets finished." if not failed else
      f"\nFailed: {failed}. Their logs were downloaded; set RUN = {failed} and Run all again.")
