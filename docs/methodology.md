# Methodology

## SVRG Algorithm

### Background

Stochastic Variance Reduced Gradient (SVRG) is an optimization method that reduces the variance of stochastic gradient estimates. This is particularly beneficial for training deep neural networks where high gradient variance can slow convergence and cause instability.

### Algorithm Overview

SVRG operates in two phases per epoch:

**Phase 1: Snapshot Computation**
- Freeze current weights: w̃ ← w
- Compute full-batch gradient: μ̃ = (1/n)Σᵢ₌₁ⁿ ∇fᵢ(w̃)
- Record per-batch losses: {L₁(w̃), L₂(w̃), ..., Lₘ(w̃)}

**Phase 2: Variance-Reduced Updates**
For each mini-batch B:
- Compute current batch gradient: ∇fB(w)
- Compute snapshot batch gradient: ∇fB(w̃)
- Update with variance reduction:
  ```
  v = ∇fB(w) - ∇fB(w̃) + μ̃
  w ← w - η·v
  ```

### Implementation Details

#### Custom Loss Function

We implement SVRG through a custom loss function:

```python
class SVRGLoss:
    def __init__(self, snapshot_loss_full, snapshot_loss_batch):
        self.snapshot_loss_full = snapshot_loss_full
        self.snapshot_loss_batch = snapshot_loss_batch
        self.counter = 0
    
    def __call__(self, y_true, y_pred):
        cross_entropy = tf.nn.softmax_cross_entropy_with_logits_v2(
            logits=y_pred, labels=y_true
        )
        variance_correction = (self.snapshot_loss_full - 
                              self.snapshot_loss_batch[self.counter])
        self.counter += 1
        return cross_entropy + variance_correction
```

#### Dual Model Architecture

SVRG requires maintaining two models:
1. **Trainable Model**: Updated with variance-reduced gradients
2. **Frozen Model**: Used for snapshot gradient computation

Weight synchronization occurs at the start of each epoch:
```python
model_frozen.set_weights(model_trainable.get_weights())
```

## Network Architectures

### LeNet-5

Two variants implemented:

**Original LeNet**
- Sigmoid activations
- No batch normalization
- ~60K parameters

**Modern LeNet**
- ReLU activations
- Batch normalization after pooling layers
- ~62K parameters
- Better suited for CIFAR-10

```
Layer Structure:
Conv2D(6, 5x5) → Pool(2x2) → BN → Conv2D(16, 5x5) → Pool(2x2) → BN
→ Dense(120) → Dense(84) → Dense(10)
```

### ResNet-110

Deep residual network with:
- 110 convolutional layers
- Skip connections every 2 layers
- Batch normalization
- ~1.7M parameters

```
Architecture:
Input → Conv1 → [Stack1: 18 blocks × 16 filters]
             → [Stack2: 18 blocks × 32 filters]
             → [Stack3: 18 blocks × 64 filters]
             → AvgPool → Dense(10)
```

**Residual Block**:
```
x → Conv → BN → ReLU → Conv → BN → (+) → ReLU
↓___________________________________|
```

## Training Protocol

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 100 |
| Epochs | 250 |
| Initial LR | 0.1 |
| Momentum | 0.9 |
| LR Schedule | ×0.1 at epochs 150, 220 |

### Data Augmentation

Applied during training:
- Random horizontal flips (50% probability)
- Random width shifts (±4 pixels)
- Random height shifts (±4 pixels)

### Variance Tracking

Gradient variance computed as:
```
Var[g₁, g₂, ..., gₖ] = (1/k)Σᵢ(gᵢ - ḡ)²
```

where:
- gᵢ = loss at batch i
- ḡ = mean loss up to batch k
- k = current batch index

Tracked at two levels:
1. **Batch-level**: Cumulative variance within epoch
2. **Epoch-level**: Final variance value per epoch

## Evaluation Metrics

### Primary Metrics

1. **Test Accuracy**: Classification accuracy on CIFAR-10 test set
2. **Gradient Variance**: Measure of training stability
3. **Convergence Speed**: Epochs to reach target accuracy
4. **Training Time**: Wall-clock time per epoch

### Comparison Methodology

- Same random seed for reproducibility
- Same data augmentation pipeline
- Same hardware (GPU configuration)
- Average over 3 independent runs (if resources permit)

## Computational Considerations

### SVRG Overhead

SVRG requires approximately 2× training time per epoch:
- 1× for snapshot gradient computation (frozen model)
- 1× for variance-reduced updates (trainable model)

### Memory Requirements

- Two models in memory simultaneously
- Batch loss history (m values per epoch)
- Minimal additional overhead: ~10% more memory

### GPU Utilization

- Both models can leverage GPU acceleration
- Sequential execution (snapshot → update)
- No need for multi-GPU setup
