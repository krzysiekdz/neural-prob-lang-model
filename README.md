# Neural Probabilistic Language Model

A TensorFlow-based implementation of a neural probabilistic language model for character-level text generation. This project implements a feedforward neural network that learns to predict the next character in a sequence, trained on Polish first names.

## Features

- **Character-level modeling**: Predicts characters based on a fixed context window
- **Neural architecture**: Multi-layer perceptron with embedding layer, hidden layer, and softmax output
- **Polish names dataset**: Trained on a collection of Polish first names (`imiona_polskie.txt`)
- **Model persistence**: Save and load trained models
- **TensorFlow implementation**: Built using TensorFlow 2.x

## Architecture

The model consists of:
- **Embedding layer**: Maps characters to dense vectors (configurable dimension)
- **Hidden layer**: Fully connected layer with tanh activation
- **Output layer**: Softmax over character vocabulary for probability distribution

## Parameters

- `n_emb`: Embedding dimension (default: 2)
- `n_context`: Context window size (default: 3) 
- `n_w1`: Hidden layer size (default: 10)

## Usage

```python
# Initialize model
model = NPLM('imiona_polskie.txt')

# Forward pass with context
result = model(['.', 'k', 'r'])  # Predict next character after "kr"

# Save/load model
model.save('model_name')
model.load('model_name')
```

This implementation serves as an educational example of neural language modeling and can be extended for text generation tasks.
