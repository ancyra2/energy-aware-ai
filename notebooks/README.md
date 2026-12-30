# EuroSAT training recipes

Talih Duran's four historical recipes document the unseen-family extension, the V4 extension, the V6 prospective cohort and the V8 expansion. The roles in each notebook refer to that stage. Consult S1 for final roles. Earlier checkpoints predate these recipes.

These notebooks can request pretrained weights and perform full optimization. Read them without running cells during numerical verification. No training or checkpoint recovery was tested. GPU availability, upstream revisions, ordered images, the historical split and applicable permissions require separate review. Consult Torch, TorchVision, NumPy, pandas, Matplotlib and scikit-learn requirements for the intended environment. V6 and V8 pin timm 1.0.30.

The portable versions replace cloud mounts and inline installation with explicit prerequisites. Provide absolute paths in the environment before starting a kernel.

| Variable | Contents |
|---|---|
| ENERGY_AI_SPLIT_DIR | Authorized original split directory containing split_seed_42.json |
| ENERGY_AI_DATA_DIR | Locally provisioned EuroSAT RGB dataset root for TorchVision |
| ENERGY_AI_OUTPUT_DIR | Separate writable location for one recipe, isolated from source data |

Dataset downloading is disabled. The original model initialization logic can still require network access. Read the original seed, split checks, architecture IDs, training schedule and checkpoint selection in the code cells. Historical hashes refer to predecessor files. Cloud-specific operator notes and execution results have been removed. Historical Colab identifiers remain part of the protocols. A matching enumeration alone cannot establish pixel identity.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for attribution and AI assistance. Authorized original code cells are covered by MIT and authorized original prose by CC BY 4.0. No rights to upstream images or pretrained models are granted here.
