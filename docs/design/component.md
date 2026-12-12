# How Kaggle, GitHub, and Hugging Face Fit Together

**The application repo contains the code, Kaggle runs model experiments, and the private Hugging Face registry delivers the resulting model files to the local app.** The final demo runs on a workstation. Once the model files are downloaded, a live Kaggle session and a Hugging Face inference endpoint are unnecessary. [Architecture](design.md) · [Project overview](../../README.md)

```mermaid
flowchart LR
    GIT["GitHub application repo<br/>Code, configs, and run manifests"]
    DATA["Training datasets<br/>SKU-110K and RPC"]
    KAGGLE["Kaggle<br/>Train and evaluate candidate models"]
    HF["Private Hugging Face Hub<br/>Weights, FAISS index, and thresholds"]
    LOCAL["Local workstation<br/>FastAPI, Streamlit, PostgreSQL, and Ollama"]
    DEMO["Final demo<br/>Shelf counts, alerts, BI, and approved actions"]
    GIT -->|"Use versioned code and settings"| KAGGLE
    DATA --> KAGGLE
    KAGGLE -->|"Upload selected model files"| HF
    KAGGLE -->|"Record metrics and exact artifact references"| GIT
    GIT -->|"Check out application code and read artifact references"| LOCAL
    HF -->|"Download files at pinned revisions"| LOCAL
    LOCAL --> DEMO
```

The diagram shows the planned full workflow. CP1 already recorded the Kaggle detector run and its pinned artifact reference. The reusable full-training runners and the integrated local demo are still pending in this checkout. [CP1 project record](../../PROJECT_STATE.md) · [CP1 evaluation manifest](../../evals/manifests/cp1_yolo11n_subset.json)

## What lives where

| Component | What goes there | What comes out |
| --- | --- | --- |
| **GitHub application repo** | Python code, YAML configs, dependency lockfile, tests, dataset audit manifests, and evaluation records. | The versioned instructions for running an experiment or the application, plus the exact locations of selected model artifacts. |
| **Kaggle** | Training datasets and the notebook or runner that executes the experiment. The full-sprint plan is to run against versioned source, data splits, and settings. | A trained detector checkpoint, recognition artifacts depending on the experiment, and evaluation results such as box accuracy, counting error, and latency. |
| **Private Hugging Face Hub** | The team registry, `nous-engine/retail-cv-bi-artifacts`, holds large release files such as detector weights and FAISS indexes, plus calibrated thresholds when available. | Downloadable artifacts addressed by registry name, commit SHA, and file path. |
| **Local workstation** | A checkout of the application repo, the downloaded artifacts, host Ollama, and the application services. Store media passes through the local privacy filter before persistence. | Overlaid detections and visible counts, timestamped observations, restock or recount alerts, read-only BI answers, and approval-gated actions. |

## Follow the actual CP1 detector

1. **Train on Kaggle.** The team fine-tuned YOLO11n on a T4 GPU with 500 SKU-110K training images and 100 validation images. The model learned to locate one class, `product`.
2. **Publish the checkpoint.** The CP1 record points to `weights/detection/cp1_yolo11n_subset/best.pt` in `nous-engine/retail-cv-bi-artifacts`, pinned at commit `1b1449d76141035377280448292818c0be15fc26`.
3. **Commit the run record.** The repo’s [CP1 manifest](../../evals/manifests/cp1_yolo11n_subset.json) records the checkpoint reference, training settings, and confidence-threshold sweep. A teammate can find the exact weights from the run record.
4. **Fetch a reproducible copy.** A teammate with registry access can use the repo’s [artifact helper](../../src/data/hf_registry.py) to download that exact checkpoint. This is the first detector artifact. A full demo release also needs the selected recognizer or embedding model, its matching FAISS catalog and thresholds, plus the application wiring.

To fetch the recorded CP1 detector from the repo root, sync the optional registry dependency and use a local `.env` containing your authorized `HF_TOKEN`. [Setup guide](../../README.md)

```bash
uv sync --frozen --group dev --extra hf
uv run --env-file .env python -m src.data.hf_registry pull \
  --path-in-repo weights/detection/cp1_yolo11n_subset/best.pt \
  --revision 1b1449d76141035377280448292818c0be15fc26 \
  --local-dir checkpoints
```

## What the final deliverable needs

- **A reproducible release.** Record the application Git commit and exact Hugging Face file references for the detector, recognizer or encoder, catalog index, label mapping, and thresholds used in the demo. Keep the detector setup and the recognition catalog versions with the evaluation evidence.
- **A working local demo.** Staff upload shelf media in Streamlit. FastAPI runs the privacy filter and vision pipeline locally and saves timestamped observations in PostgreSQL. The dashboard displays counts and alerts. Ollama serves local product-label drafts and BI responses. LangGraph supports the planned manager-approved replenishment workflow.
- **A report tied to the same release.** Link the run manifests and held-out evaluation results so the team can explain which models were used, how well they counted, and how the two workflows compared.

Hugging Face also appears in the proposal as an optional synthetic-data web preview. The private **Hub registry** is the artifact store used by the training-to-demo workflow. The capstone’s primary deployment is the local workstation. [Team 29 Proposal v8](https://github.com/nous-engine/retail_project/releases/download/v0.1-proposal/Team29_RetailCV_Capstone_Project_Proposal_v8.pdf) · [Milestone tracker](../../PROJECT_STATE.md)
