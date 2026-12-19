::: {align="center"}
# AdaptAI Studio

### A Cloud-Based Studio for Parameter-Efficient Large Language Model Adaptation

**Build · Prepare · Fine-tune · Evaluate · Experiment**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Hugging Face](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/Technique-PEFT%20%2B%20LoRA-blue)](https://huggingface.co/docs/peft)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*A practical workspace for preparing datasets, configuring parameter-efficient fine-tuning jobs, monitoring experiments, and testing adapted language models.*
:::

---

## Overview

**AdaptAI Studio** is a web-based workspace designed to make Large Language Model (LLM) adaptation more accessible. It brings dataset preparation, training configuration, experiment tracking, and model testing into a single workflow.

The platform uses **Parameter-Efficient Fine-Tuning (PEFT)** techniques, particularly **Low-Rank Adaptation (LoRA)** and **Quantized LoRA (QLoRA)**, to adapt supported language models without updating all of their parameters.

The academic project is titled **"Efficient Large Language Model Adaptation Using Parameter-Efficient Fine-Tuning and LoRA."** The platform is demonstrated through an **AI-Based Cybersecurity Incident Investigation Assistant**, while its workflow is designed to support other domain-specific datasets and use cases.

## At a glance

| Area | What the platform supports |
|---|---|
| Dataset workflow | Upload, inspect, map, convert, and prepare datasets |
| Data preparation | Quality checks, duplicate handling, and train/validation/test splitting |
| Model configuration | Select a supported base model and configure LoRA/QLoRA settings |
| Training workflow | Configure and submit fine-tuning jobs to an external GPU worker |
| Experiment tracking | View project and training-run information |
| Model testing | Test a configured model through the playground when inference is connected |
| Extensibility | Adapt the workflow to different task domains and datasets |

> **Compute note:** Training and live inference require a reachable, correctly configured GPU worker and inference service. A saved project or submitted job waiting for a worker does not mean that training has completed.

## Demonstration use case: Cybersecurity incident investigation

The current demonstration applies the platform to cybersecurity incident data. The intended assistant workflow is to interpret incident information and produce structured investigation-oriented responses grounded in the supplied data.

The demonstration dataset contains incident attributes such as:

- Attack type and target system
- Incident outcome and severity
- Attacker and target IP addresses
- Attack duration and data compromised
- Security tools used
- User role, location, and industry
- Response time and mitigation method

The dataset is prepared for instruction-style model adaptation. Data quality and semantic consistency should be reviewed before a final training run.

## Model fine-tuning pipeline — original implementation

This diagram preserves the repository's original model-level pipeline: data preparation, LoRA SFT, optional DPO, inference, serving, and held-out evaluation.

```mermaid
flowchart TB
    subgraph Data["Data"]
        direction LR
        Raw["data/raw/seed_tasks.jsonl<br/>80 instruction / response pairs"]:::input
        Prefs["data/preferences.jsonl<br/>prompt / chosen / rejected<br/>→ DPO only"]:::input
    end

    Prep["src/prepare_data.py<br/>validate → train / held-out split"]:::process
    TrainSet["data/processed/train<br/>68 examples"]:::store
    TestSet["data/processed/test<br/>12 held-out examples"]:::store
    Cfg["configs/*.yaml<br/>--config"]:::entry
    SFT["src/train.py — LoRA SFT<br/>peft + Trainer · response-only loss · QLoRA"]:::model
    SFTOut["outputs/&lt;run-name&gt;/<br/>adapter_model.safetensors + tokenizer + config"]:::store
    DPO["src/train_dpo.py<br/>merge SFT → base + preferences<br/>fresh DPO LoRA vs frozen ref"]:::model
    DPOOut["outputs/&lt;run-name&gt;-dpo/"]:::store
    Infer["src/inference.py<br/>single-prompt / interactive CLI"]:::output
    Serve["src/serve.py<br/>FastAPI: GET /health + POST /generate"]:::output
    Eval["src/evaluate.py<br/>held-out perplexity<br/>side-by-side + LLM-as-judge"]:::output
    Results["eval/results.md<br/>base vs tuned report"]:::output

    Raw --> Prep
    Prep --> TrainSet
    Prep --> TestSet
    Cfg --> SFT
    TrainSet --> SFT
    SFT --> SFTOut
    SFTOut --> Infer
    SFTOut --> Serve
    SFTOut --> Eval
    TestSet --> Eval
    Eval --> Results
    SFTOut --> DPO
    Prefs --> DPO
    DPO --> DPOOut
    DPOOut --> Infer
    DPOOut --> Serve
    DPOOut --> Eval

    classDef input fill:#e1f5fe,stroke:#0288d1,color:#01579b
    classDef process fill:#fff3e0,stroke:#ef6c00,color:#e65100
    classDef store fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    classDef entry fill:#f3e5f5,stroke:#7b1fa2,color:#4a148c
    classDef model fill:#ede7f6,stroke:#5e35b1,color:#311b92
    classDef output fill:#fce4ec,stroke:#c2185b,color:#880e4f
```

### Advanced pipeline — recommended extensions

The following diagram extends the existing pipeline with production-oriented quality gates and lifecycle stages. These are **enhancement targets/documented workflow stages**; a stage should only be described as implemented after it is verified in the codebase.

```mermaid
flowchart TB
    A["Dataset ingestion<br/>CSV / JSONL / supported formats"] --> B["Schema & format validation"]
    B --> C["Data quality profiling<br/>missing values · duplicates · label checks"]
    C --> D["Preprocessing & instruction conversion"]
    D --> E["Tokenization & length validation"]
    E --> F["Leakage-aware train / validation / test split"]
    F --> G["Base model selection & config validation"]
    G --> H["LoRA / QLoRA adapter configuration"]
    H --> I["SFT training<br/>checkpointing · logs · reproducible config"]
    I --> J{"Optional preference optimization?"}
    J -- Yes --> K["Preference data validation & DPO"]
    J -- No --> L["Candidate adapter"]
    K --> L
    L --> M["Evaluation gate<br/>loss · perplexity · task metrics · response review"]
    M --> N{"Quality acceptable?"}
    N -- No --> O["Inspect errors & revise data/config"]
    O --> D
    N -- Yes --> P["Package adapter & model metadata"]
    P --> Q["Inference / API deployment"]
    Q --> R["Playground & human validation"]
    R --> S["Experiment tracking & comparison"]
    S --> T["Versioned results and reproducibility record"]
```

**What is advanced here:** explicit dataset-quality gates, token-length checks, leakage-aware splitting, configuration validation, checkpoint/log tracking, evaluation-based acceptance, adapter packaging, human review, and reproducibility records. Optional DPO remains optional and depends on a valid preference dataset.

## Main workspace areas

| Workspace | Purpose |
|---|---|
| **Dashboard** | Overview of projects, supported models, and worker connectivity |
| **Project Wizard** | Guided project creation, dataset upload, conversion, and training configuration |
| **My Projects** | Access saved fine-tuning projects |
| **Training Monitor** | Inspect training-job status and available run information |
| **Model Playground** | Try model prompts when a usable inference endpoint and model are connected |
| **Experiment History** | Review recorded experiments |
| **Advanced Settings** | Configure additional fine-tuning options |

## Fine-tuning approach

AdaptAI Studio is built around parameter-efficient adaptation.

### LoRA

LoRA adds trainable low-rank adapter matrices to selected layers of a frozen base model. This reduces the number of trainable parameters compared with full fine-tuning.

### QLoRA

QLoRA loads the base model in a quantized format and trains LoRA adapters on top of it. This can reduce GPU memory requirements and make fine-tuning smaller models more accessible.

### Example configuration

The following settings describe the previously tested Qwen 2.5 1.5B baseline configuration. They are an example, not a universal recommendation for every dataset or model.

| Parameter | Example value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| LoRA rank (`r`) | `16` |
| LoRA alpha | `32` |
| Epochs | `3` |
| Learning rate | `0.0002` |
| Quantization option | 4-bit NF4 (QLoRA), where supported |
| Compute | External CUDA GPU worker |

Actual settings should be selected according to the model architecture, dataset, and available GPU memory.

## AdaptAI Studio system architecture

At a high level, the platform separates the web application from the compute-intensive training and inference workloads.

```mermaid
flowchart LR
    U["User"] --> UI["AdaptAI Studio UI<br/>Dashboard · Project Wizard · My Projects"]
    UI --> API["Application API"]
    API --> UP["Dataset upload & inspection"]
    UP --> MAP["Column mapping & conversion preview"]
    MAP --> DP["Dataset preparation"]
    API --> CFG["Training configuration<br/>model · LoRA/QLoRA · hyperparameters"]
    DP --> JOB["Training job"]
    CFG --> JOB
    JOB --> W["External cloud GPU worker"]
    W --> FT["PEFT training<br/>LoRA / QLoRA · optional DPO"]
    FT --> AD["Trained adapter & checkpoints"]
    W --> MON["Training logs & status"]
    MON --> TM["Training Monitor"]
    AD --> EV["Evaluation service"]
    AD --> INF["Inference service"]
    INF --> PG["Model Playground"]
    EV --> EH["Experiment results & metrics"]
    EH --> HIST["Experiment History"]
    TM --> UI
    PG --> UI
    HIST --> UI
```

**Compute separation:** The application manages projects and workflow configuration. The external worker performs GPU-dependent training, while the inference service provides model responses when configured and available.

## Previous baseline experiment

A Qwen 2.5 1.5B baseline run was completed using the original 80-example seed dataset. This run validates the baseline fine-tuning workflow; it is **not** the final cybersecurity-specific training result.

| Item | Recorded result |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Dataset | 80 examples |
| Training / test split | 68 / 12 |
| LoRA rank / alpha | 16 / 32 |
| Epochs | 3 |
| Optimizer steps | 102 |
| Trainable parameters | 18,464,768 (about 1.18%) |
| Base perplexity | 9.06 |
| Tuned perplexity | 8.31 |

These figures belong to the recorded baseline run only. They should not be presented as cybersecurity dataset results. The cybersecurity-specific fine-tuning and final evaluation must be completed separately before reporting domain-specific performance.

## Repository structure

```text
.
├── src/                  # Model training, evaluation, inference, and utilities
├── worker/               # External GPU worker implementation
├── configs/              # Fine-tuning configuration files
├── data/                 # Seed data and dataset-related assets
├── eval/                 # Evaluation reports and utilities
├── tests/                # Automated tests
├── scripts/              # Helper scripts
├── .github/workflows/    # CI workflows
├── requirements.txt
├── .env.example
└── README.md
```

The exact contents may evolve as the application is developed. Generated datasets, model weights, adapters, credentials, and runtime artifacts should be managed separately from source control.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Anaj-narinV/Efficient-LLM-Fine-Tuning-Using-PEFT-and-LoRA.git
cd Efficient-LLM-Fine-Tuning-Using-PEFT-and-LoRA
```

### 2. Create a Python environment

Python 3.12 is the tested development environment for the project.

```bash
py -3.12 -m venv .venv
```

Activate it:

**Windows**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Some GPU-specific packages and settings may depend on the CUDA version and the worker environment. Follow the worker setup instructions and use a compatible PyTorch build.

### 4. Configure connected services

Configure the required application and worker environment variables using the project's environment template and deployment instructions. Keep API keys and credentials in environment variables or a secret manager; never commit real secrets to Git.

The cloud training workflow requires a reachable external GPU worker. Live model testing also requires a configured inference endpoint.

> **Setup reminder:** This repository contains both application and worker components. Use the project-specific deployment instructions for the web application and the worker rather than assuming that installing the Python requirements alone starts the complete platform.

## Evaluation and responsible reporting

A successful training job is not, by itself, proof that a model is accurate or safe for incident investigation.

Before presenting final results:

1. Verify the dataset schema, labels, missing values, duplicates, and semantic consistency.
2. Keep training, validation, and test data separate.
3. Evaluate the adapted model on held-out cybersecurity examples.
4. Compare base and adapted model outputs using the same prompts and evaluation conditions.
5. Review incorrect, unsupported, or fabricated responses.
6. Report only metrics and demonstrations that were actually measured.

For cybersecurity use, model responses should support human investigation rather than replace security professionals or incident-response procedures.

## Current project scope

The platform's baseline fine-tuning workflow has been exercised with a Qwen 2.5 1.5B model. The cybersecurity dataset has been prepared for the project workflow, but the final cybersecurity-specific GPU training, inference validation, and domain-specific evaluation should be completed before claiming those results as finished.

## Contributing

Contributions that improve dataset handling, supported model integrations, training reliability, evaluation, documentation, and usability are welcome. Please describe the change and its test coverage clearly.

## License and upstream acknowledgements

This project is distributed under the MIT License. See the [`LICENSE`](LICENSE) file for the applicable license terms and required notices.

The codebase builds on an existing MIT-licensed LLM fine-tuning pipeline and has been adapted and extended as **AdaptAI Studio**. The original license and copyright notices are retained in accordance with the upstream license.

---

::: {align="center"}
**AdaptAI Studio**\
*Making parameter-efficient LLM adaptation more accessible.*
:::
