# micrograd — Backpropagation & Neural Networks from Scratch

A minimal, from-scratch implementation of a scalar **autograd engine** (`Value`) and **neural network library** (`Neuron`, `Layer`, `MLP`) in Python, paired with an interactive browser explainer and step-by-step animation clips.

Inspired by Andrej Karpathy's *"The spelled-out intro to neural networks and backpropagation: building micrograd"*.

---

## What's Inside

| File / Folder | Description |
| :--- | :--- |
| [`main.ipynb`](main.ipynb) | End-to-end Jupyter notebook covering numerical derivatives, the `Value` class, topological-sort `backward()`, computation graph SVGs, PyTorch gradient verification, and training a `3 → 4 → 4 → 1` MLP. |
| [`micrograd_ Backprop from Scratch.html`](micrograd_%20Backprop%20from%20Scratch.html) | Self-contained interactive study guide with clickable backward-pass quizzes, multiplication-rule sliders, gradient descent simulator, and live in-browser MLP training (zero setup). |
| [`index.html`](index.html) | Entry point redirecting to the interactive HTML explainer for GitHub Pages hosting. |
| [`videos/`](videos/) | Short visual walkthrough animations of forward/backward passes and gradient flow. |
| [`requirements.txt`](requirements.txt) | Python dependencies for running the notebook locally. |

---

## Core Concepts Covered

1. **Derivatives as Slope** — Intuition via finite differences: `(f(x + h) - f(x)) / h`.
2. **Computation Graph (`Value`)** — Tracking `data`, `grad`, `_prev`, `_op`, and local `_backward` closures across `+`, `*`, `-`, `/`, `**`, `exp`, and `tanh`.
3. **Reverse-Mode Autodiff (`backward()`)** — Building a topological ordering of nodes, seeding `L.grad = 1.0`, and propagating gradients in reverse.
4. **Gradient Accumulation & Zeroing** — Why `_backward` uses `+=` (multivariable chain rule for reused nodes) and why `p.grad = 0.0` is required before each training step.
5. **Neural Network Building Blocks** — Composing `Neuron` → `Layer` → `MLP` purely from scalar `Value` operations.
6. **PyTorch Verification** — Cross-checking custom `Value` gradients against `torch.Tensor.backward()`.
7. **Gradient Descent Training Loop** — Forward pass → squared-error loss → zero grads → `loss.backward()` → parameter update (`p.data += -lr * p.grad`).

---

## Quickstart

### Option 1: Interactive Browser Demo (No Install Needed)
Open [`micrograd_ Backprop from Scratch.html`](micrograd_%20Backprop%20from%20Scratch.html) directly in any browser to step through backpropagation, test local gradients, and train a neural network live.

### Option 2: Run the Notebook Locally
```bash
git clone https://github.com/aparmitsrivastav01-hub/micrograd.git
cd micrograd
pip install -r requirements.txt
jupyter notebook main.ipynb
```

> **Note:** `draw_dot()` uses Graphviz when `dot` is available on your system `PATH` and automatically falls back to a built-in pure-Python SVG renderer otherwise, so every cell runs cleanly out of the box.

---

## Results Snapshot

Training a `MLP(3, [4, 4, 1])` on 4 binary-target examples (`[+1, -1, -1, +1]`) over 30 gradient-descent steps (`lr = 0.05`, `random.seed(42)`):

- **Initial loss (step 0):** `5.2305`
- **Final loss (step 29):** `0.0524`
- **Final predictions:** `[0.877, -0.928, -0.853, 0.898]`
