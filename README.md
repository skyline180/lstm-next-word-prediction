# LSTM Next Word Prediction using PyTorch

## Overview

This project implements a Next Word Prediction Language Model using an LSTM (Long Short-Term Memory) network in PyTorch.

The model learns word sequences from text data and predicts the most likely next word given an input phrase.

## Features

- Text preprocessing with NLTK
- Vocabulary construction
- Sequence generation
- Sequence padding
- Custom PyTorch Dataset
- DataLoader pipeline
- Embedding Layer
- LSTM Layer
- Fully Connected Output Layer
- Next-word prediction
- Text generation

## Model Architecture
```
Input Sequence

    ↓

Embedding Layer (100 dimensions)

    ↓

LSTM Layer (150 hidden units)

    ↓

Dropout (0.3)

    ↓

Fully Connected Layer

    ↓

Vocabulary Prediction
```
## Technologies Used

- Python
- PyTorch
- NumPy
- NLTK
- Scikit-learn

## Training

Run:

```
python train.py
```

The trained model will be saved as:

```
saved_model.pth
```

## Example

Input:

Daniel checked the ticket

Output:

Daniel checked the ticket in his pocket and walked toward the train

## Future Improvements

- Train on larger datasets
- Add validation set
- Use GRU and Transformer architectures
- Implement Beam Search
- Deploy using Streamlit

## Author

Md. Shahat Akash
