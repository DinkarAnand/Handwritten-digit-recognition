# CLAUDE.md

## Project Overview

Handwritten digit recognition using a 2-layer neural network built from scratch with NumPy. Classifies 28x28 pixel grayscale images of digits (0-9) from the Kaggle digit-recognizer (MNIST-like) dataset. This is an educational implementation — no ML frameworks are used.

## Repository Structure

```
Handwritten-digit-recognition/
├── Code          # Single Python script containing the entire implementation
└── CLAUDE.md     # This file
```

There is one source file (`Code`, no `.py` extension) containing all data loading, model definition, training, and evaluation logic in ~108 lines.

## Dependencies

- **numpy** — matrix operations, forward/backward propagation math
- **pandas** — CSV data loading
- **matplotlib** — visualization of predictions

No `requirements.txt` exists. Install manually:
```bash
pip install numpy pandas matplotlib
```

## How to Run

```bash
python Code
```

**Important:** The script expects the Kaggle digit-recognizer dataset at `/kaggle/input/digit-recognizer/train.csv`. It is designed to run in a Kaggle notebook environment. To run locally, update the data path on line 5.

## Model Architecture

```
Input (784) → Dense(10, ReLU) → Dense(10, Softmax) → Output (10 classes)
```

| Layer   | Weights Shape | Bias Shape | Activation |
|---------|--------------|------------|------------|
| Hidden  | (10, 784)    | (10, 1)    | ReLU       |
| Output  | (10, 10)     | (10, 1)    | Softmax    |

### Hyperparameters (hardcoded)

- Learning rate: `0.10`
- Iterations: `500`
- Dev set size: `1000` samples
- Weight initialization: uniform random `[-0.5, 0.5]`

## Key Functions

| Function | Location | Purpose |
|----------|----------|---------|
| `init_params()` | `Code:21` | Random weight/bias initialization |
| `ReLU()` / `ReLU_deriv()` | `Code:28`, `Code:42` | Activation function and its derivative |
| `softmax()` | `Code:31` | Output layer activation |
| `forward_prop()` | `Code:35` | Forward pass through both layers |
| `one_hot()` | `Code:45` | Label encoding for cross-entropy loss |
| `backward_prop()` | `Code:51` | Gradient computation via backpropagation |
| `update_params()` | `Code:60` | Gradient descent parameter update |
| `gradient_descent()` | `Code:73` | Main training loop |
| `make_predictions()` | `Code:85` | Inference on new data |
| `test_prediction()` | `Code:90` | Visualize a single prediction with matplotlib |

## Data Pipeline

1. Load CSV with pandas (`train.csv` — 42,000 rows, 785 columns: 1 label + 784 pixels)
2. Convert to NumPy array and shuffle
3. Split: first 1,000 rows → dev set, remainder → training set
4. Transpose so columns = samples (shape: `(784, N)`)
5. Normalize pixel values to `[0, 1]` by dividing by 255

## Code Conventions

- No module structure — single flat script with functions and top-level execution
- No type hints or docstrings
- Variables follow ML notation conventions: `W1`, `b1`, `Z1`, `A1`, `dW1`, `db1`
- Global variable `m` (total samples) is used inside `backward_prop` — be careful when refactoring
- Top-level code runs training immediately on import/execution (lines 84, 101-106)

## Known Issues / Caveats

- **Hardcoded Kaggle path** (`Code:5`): `/kaggle/input/digit-recognizer/train.csv` — must be changed for local execution
- **Global variable dependency**: `backward_prop()` uses the global `m` (total dataset size) rather than computing from input shapes — this is a subtle bug source if the data split changes
- **No numerical stability in softmax**: `np.exp(Z)` can overflow for large Z values; a stable implementation would subtract `max(Z)` first
- **Bias gradient reduction** (`Code:55`, `Code:58`): `np.sum(dZ)` reduces to a scalar instead of preserving shape `(10, 1)` — should use `np.sum(dZ, axis=1, keepdims=True)`
- **No model persistence**: Trained weights are not saved to disk
- **No requirements.txt or .py extension** on the source file
- **Bare expression** on line 20 (`Y_train`) has no effect

## Testing

No automated test suite. Manual validation is done by:
1. Printing accuracy every 10 iterations during training (`Code:79-82`)
2. Visually inspecting 4 sample predictions via matplotlib (`Code:101-104`)
3. Computing accuracy on the 1,000-sample dev set (`Code:105-106`)

## Development Guidelines

- When modifying the neural network, keep the from-scratch NumPy approach — don't introduce ML frameworks unless explicitly requested
- If refactoring, extract the data path into a configurable variable at the top of the file
- Consider adding a `requirements.txt` if adding dependencies
- The file should be renamed to `Code.py` for standard Python tooling compatibility if restructuring
