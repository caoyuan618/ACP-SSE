## ACP-SSE: Automatic Channel Pruning by Searching with Structure Embedding for Hash Network

PyTorch implementation of “Automatic Channel Pruning by Searching with Structure Embedding for Hash Network”.

### Overview

ACP-SSE:

- Encodes CNN architectures into graphs via structure embedding
- Learns graph embeddings with contrastive learning (GraphSAGE)
- Searches and evaluates pruning configurations for hash networks

### Setup

- Python 3.8+
- PyTorch 1.8+
- CUDA-enabled GPU recommended
- torch-geometric and companions

Install dependencies:

```bash
pip install -r requirements.txt
```

### Project Structure

```plaintext
ACP-SSE-main/
├── README.md
├── requirements.txt
├── model/                      # Pretrained weights (place your .pth here)
├── rate/                       # Generated prune-rate csvs (created at runtime)
├── result/                     # Inference and evaluation outputs (created at runtime)
└── src/
    ├── main.py                 # Train GCN encoder and run search/inference
    ├── backbone_hash.py        # Train baseline hash network
    ├── fine_tune.py            # Lightweight fine-tuning on top-M candidates
    ├── ev_map.py               # Final full fine-tuning on top-K candidates
    ├── script/
    │   ├── dataloader.py       # Build graph datasets
    │   └── get_prune_rate.py   # Generate prune-rate combinations
    ├── dhm/
    │   └── model.py            # Hash networks and GraphSAGE encoder
    ├── loss/
    │   └── hash_loss.py        # Hash-specific loss functions
    └── utils/
        ├── graph.py            # CNN-to-graph conversion utilities
        ├── pruning.py          # Pruning helpers
        ├── rates.py            # Prune-rate IO
        ├── retrieval.py        # Hash retrieval metrics
        ├── training.py         # Training utilities
        └── util.py             # Glue functions (training/eval wrappers)
```

### DataSet

- CIFAR-10 
- Imagenet100：
- 通过网盘分享的文件：https://pan.baidu.com/s/1OZvj8ZZIzyTXFxSjC_5PgA?pwd=u52u

### CLI Arguments (src/main.py)

```text
--hidden_dim            (int,  default: 128)   GraphSAGE hidden dimension
--output_dim            (int,  default: 64)    GraphSAGE output embedding size
--epochs                (int,  default: 10)    Contrastive training epochs
--lr                    (float,default: 0.01)  Learning rate for Adam
--top_k                 (int,  default: 10)    Top-K candidates for evaluation
--model_path            (str,  default: ./model/best_vgg16_hash_64bit.pth)
--rate_dir              (str,  default: ./rate/vgg16)   Directory for rate files
--result_dir            (str,  default: ./result/vgg16) Output directory
--target_combinations   (int,  default: 500000)         Total prune-rate combinations
--batch_size            (int,  default: 32)             Batch size for training/inference
```

Run help:

```bash
python src/main.py --help
```

### Typical Workflow

1) Train baseline hash model (if needed)

```bash
python src/backbone_hash.py
```

2) Generate prune-rate candidates (optional; main.py can generate dynamically)

```bash
python src/script/get_prune_rate.py
```

3) Train GCN encoder and search

```bash
python src/main.py --hidden_dim 128 --output_dim 64 --epochs 10 --lr 0.01 --top_k 10
```

Outputs:

- Prune-rate csvs under `./rate/<backbone>/...`
- Search results under `./result/<backbone>/result.txt`

Logging:

- The program emits INFO-level logs to the console (device, model loading, data
  generation progress, epoch losses, and per-group timing).

4) Lightweight fine-tuning on top-M

```bash
python src/fine_tune.py
```

5) Final fine-tuning on top-K

```bash
python src/ev_map.py
```

