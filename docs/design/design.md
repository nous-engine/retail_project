# Team 29 Capstone Architecture

The capstone turns shelf photos and short videos into timestamped product counts, inventory alerts, and plain-language answers. The diagrams show the target architecture from the submitted proposal. The implementation table maps it to the current checkout. [Project overview](../../README.md) · [Team 29 Proposal v8](https://github.com/nous-engine/retail_project/releases/download/v0.1-proposal/Team29_RetailCV_Capstone_Project_Proposal_v8.pdf) · [Glossary](terminology.md)

## 1. Training, evaluation, and model delivery

```mermaid
flowchart LR
    SKU["SKU-110K shelf photos and product boxes"] --> DA["D1 data audit and YOLO label conversion"]
    RPC["RPC product images and category labels"] --> RA["R1 data audit and crop preparation"]
    DA --> DT["Kaggle GPU<br/>Train one-class YOLO detector"]
    RA --> RT["Kaggle<br/>Train ResNet-50 and benchmark embedding models"]
    RT --> IX["RPC benchmark FAISS index<br/>Training examples only"]
    DT --> SELECT["Select models and operating thresholds"]
    RT --> SELECT
    VAL["Validation splits"] --> SELECT
    IX --> RPCCAL["Calibrate offline RPC thresholds"]
    RPCVAL["RPC validation split"] --> RPCCAL
    RPCCAL --> RPCEVAL["Offline RPC evaluation<br/>R3–R6 and I1"]
    IX --> RPCEVAL
    RPCTEST["Held-out RPC examples"] --> RPCEVAL
    RPCEVAL --> RESULTS["Final metrics in Git and MLflow"]
    SELECT --> TEST["Evaluate fixed models and thresholds"]
    HOLD["Detector test split and held-out local shelf sessions"] --> TEST
    TEST --> RESULTS
    SELECT --> HF["Private Hugging Face registry<br/>Pinned store release models and settings"]
    STORE["Store reference catalog"] --> STOREIX["Store FAISS index"]
    STOREIX --> WS["Local workstation runs store recognition"]
    HF --> WS
```

- **SKU-110K teaches the detector where packages are.** Every valid box has the same label, `product = 0`. Compare detector candidates using box quality, counting error, latency, and GPU memory.
- **RPC benchmarks which product a crop resembles.** ResNet-50 is the supervised baseline. CLIP and DINOv2 are embedding candidates, with SigLIP 2 also in the experiment plan. FAISS indexes training references. Validation selects the unknown-rejection thresholds, and held-out examples measure how well those thresholds generalize.
- **Local shelf media tests the combined pipeline.** The plan calls for permissioned Indian shelf photos and short videos held out by capture session, with known and unfamiliar products. The store reference catalog is separate from the RPC benchmark index.
- **Kaggle provides compute for experiments.** CP1 trained YOLO11n on a Kaggle T4 GPU. The private registry stores model artifacts by commit SHA. At demo time, the local workstation loads those artifacts and runs inference locally. [CP1 manifest](../../evals/manifests/cp1_yolo11n_subset.json) · [Experiment plan](../../PROJECT_STATE.md)

## 2. Store runtime

```mermaid
flowchart TB
    STAFF["Store staff or manager"] --> UI["Streamlit dashboard"]
    UI -->|"Upload photo or video"| API["FastAPI service"]
    API --> PRIV["OpenCV YuNet<br/>Blur faces and strip image metadata in memory"]
    PRIV --> DET["YOLO<br/>Find package boxes"]
    DET --> CROP["Crop quality checks"]
    CROP --> REC["Product recognition<br/>Selected encoder and CPU FAISS lookup"]
    STOREIX["Store FAISS index"] --> REC
    REC --> COUNT["Count visible items by shelf and product<br/>Track packages across video frames"]
    REC -->|"Unknown product crop"| VLM["Local Ollama Qwen3.5 4B<br/>Draft readable product attributes"]
    VLM --> SKUAPP["Manager reviews proposed SKU"]
    SKUAPP -->|"Approve store entry"| STOREIX
    COUNT --> OBS["Timestamped observations and detected items"]
    OBS --> RULES["Reconciliation rules"]
    STOCK["Recorded shelf and backroom stock"] --> RULES
    RULES --> ALERT["Recount, low-stock, or purchase-review alert"]
    ALERT --> UI
```

FastAPI is the planned service boundary. The upload path applies privacy filtering before any media persistence. YOLO finds product boxes, recognition assigns known labels or flags unknowns, and video tracking helps count each physical facing once across frames. The local Ollama model also handles BI requests. A shared asynchronous lock is planned to coordinate GPU work within the 6 GB VRAM budget, with FAISS search on the CPU. [Privacy code](../../src/data/privacy.py) · [Inference config](../../configs/recognizer.yaml) · [Agent config](../../configs/agents.yaml)

The RPC benchmark FAISS index is isolated from the live Indian store catalog and used exclusively for offline `R3–R6` and `I1` benchmarking.

### How a scan leads to a stock action

```mermaid
flowchart LR
    OBS["Append-only shelf observations"] --> READ["Inventory data and alerts"]
    LEDGER["Stock balances and inventory ledger"] --> READ
    READ --> A["Workflow A<br/>Read-only BI and rule-based alerts"]
    A --> STAFF["Staff reviews the answer or alert"]
    READ --> B["Workflow B<br/>LangGraph investigates and proposes"]
    B --> GATE["Authenticated manager approval"]
    GATE -->|"Approved and still valid"| TASK["Backend records confirmed transfer"]
    TASK -->|"Backroom debit and shelf credit together"| LEDGER
    TASK --> VERIFY["Verify task status or follow-up observation"]
    SALE["Confirmed checkout or POS sale"] -->|"Post sale once"| LEDGER
```

An observation records what the camera saw, when it saw it, and which model and catalog versions were used. Reconciliation can recommend replenishment, ask for a recount when the scan is stale or uncertain, or flag a purchase review when there is no backroom stock. For example, a shelf target of 8, a reliable visible count of 3, and 12 available in the backroom produce a recommendation to move 5. The backend changes both balances in one transaction when executing the approved transfer. [Inventory logic](../../src/inventory/reconciliation.py) · [Checkout decision](../decisions/week5_billing_contract_freeze.md)

Workflow A is the baseline for measuring Workflow B in the mentor’s experiment brief. A manager can ask “Which shelves need restocking?” and get an answer grounded in read-only inventory data and observation timestamps. Workflow B adds investigation, a proposed action, a persisted approval gate, and a verification step. The backend must check approval and handle retries safely before changing stock. [Inventory config](../../configs/inventory.yaml)

## 3. Implementation map

| Component | Current checkout |
| --- | --- |
| OpenCV YuNet and dataset audits | Working standalone privacy, SKU-110K conversion, and RPC preparation commands. [Data modules](../../src/data) |
| Model training and artifacts | Subset YOLO11n run recorded, with a pinned checkpoint reference. Full training and evaluation runners and release artifacts are pending in the checkout. [Evaluation manifests](../../evals/manifests) · [Artifact CLI](../../src/data/hf_registry.py) |
| Local inference | Ollama GPU health CLI exists. Integrated detector, recognition, video tracking, and shared GPU coordination remain to be wired. [Inference code](../../src/inference) |
| Inventory | SQLAlchemy schema, SQLite setup, inventory-health view, and replay-tested reconciliation functions exist. Alembic migrations, PostgreSQL role enforcement, and concurrent integration tests are pending. [Inventory code](../../src/inventory) |
| Application and deployment | FastAPI, Streamlit, Workflow A BI, Workflow B orchestration, and Docker Compose are planned for integration and deployment. [API](../../api) · [Dashboard](../../dashboard) · [BI](../../src/bi) · [Agents](../../src/agents) · [Docker](../../docker) |
