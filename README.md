# NAS for LLaVA Vision Encoder

This repository contains a Differentiable Architecture Search (DARTS) framework to optimize the Vision Transformer (ViT) encoder for LLaVA-Lightning (v1.5).

## System Architecture & Implementation

### 1. Vision Super-Network (`src/nas_llava/super_vision_encoder.py`)
A differentiable super-network implementing a **Search Space** with the following dimensions:
- **Patch Sizes**: `[8, 14, 16]`
- **Transformer Depths**: `[4, 6, 8, 10]` layers
- **Embedding Dimensions**: `[256, 384, 512]`
- **Attention Heads**: `[4, 6, 8, 12]`
- **MLP Ratios**: `[2, 3, 4]`
- **Pooling Strategies**: `["none", "linear", "attention"]`

**Key Mechanism**: Implements `MixedOp` with **Gumbel-Softmax Sampling (GDAS)** to efficiently search over candidate operations while maintaining differentiability.

### 2. DARTS Optimization Loop (`darts_manager.py`)
Implements a bi-level optimization strategy where:
- **Weights ($\theta$)** are updated on the training set.
- **Architecture Parameters ($\alpha$)** are updated on the validation set.
- Includes **Gradient Clipping** and separated optimizers (`optimizer_w`, `optimizer_a`).

### 3. Multi-Objective Loss Function
Optimizes for both VQA accuracy and efficiency using the formulation:
$$ L_{total} = L_{VQA} + \sum \lambda_i \log(\text{Metric}_i + 1) $$
Supported metrics include **FLOPs**, **Latency**, **Parameter Count**, and **Visual Token Count**.

### 4. Efficiency Estimator (`src/nas_llava/efficiency_metrics.py`)
Provides differentiable cost estimation for the super-network, calculating FLOPs per forward pass and profiling latency using CUDA events.

### 5. Architecture Extraction & Final Training
- **Extraction (`extract_final_architecture.py`)**: Discretizes the trained super-network into a static configuration (`best_arch.json`).
- **Retraining (`train_final.py`)**: Constructs a standard Vision Transformer from the discovered configuration and trains it from scratch.

### 6. Visualization & Interpretability (`dashboard.py`)
- **Streamlit Dashboard**: realtime visualization of search progress, Pareto frontiers, and architecture evolution.
- **Interpretability**: Includes Grad-CAM and Saliency Map generation to analyze model attention.

## Installation

1. **Prerequisites**: Ensure you have Python 3.8+ and PyTorch installed.
2. **Install Dependencies**:
   ```bash
   python3 -m pip install -r requirements.txt
   ```
3. **Install Package**:
   ```bash
   python3 -m pip install -e .
   ```

## Usage

### 1. Configuration
Modify `config.json` to set your dataset paths and search hyperparameters.

### 2. Search Phase (DARTS)
Run the search ensuring you have access to VQAv2 data (or use debug mode for mock data).
```bash
python search.py --config config.json
```
For debug mode (using random tensors):
```bash
python search.py --debug
```
This produces a `best_arch.json` file.

### 3. Final Training
Train the discovered architecture from scratch.
```bash
python train_final.py --arch best_arch.json --config config.json
```

## Structure
- `src/nas_llava/supernet.py`: The One-Shot Super-Network.
- `src/nas_llava/darts_manager.py`: Optimization logic.
- `src/nas_llava/search_space.py`: Primitives (MixedOp, etc).

## Note on LLaVA Integration
This repository builds the *Vision Encoder* component. To integrate with full LLaVA training:
1. Replace `DummyLLaVAModel` in `search.py` with the actual frozen LLaVA LLM + Projector.
2. Ensure the `forward_fn` computes the actual VQA generation loss.
