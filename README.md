# Compiler Error Explainer 

A custom-built, decoder-only Transformer language model designed to translate complex compiler errors into natural language explanations. This project features a completely from-scratch implementation of a GPT-style LLM and tokenizer, trained specifically on specialized programming Q&A data.

## Project Highlights
* **GPT-Style Transformer from Scratch:** Implemented a 6.9M parameter decoder-only transformer using PyTorch. The architecture utilizes 6 decoder layers and 8-head attention, trained entirely without pretrained weights.
* **Custom Tokenization:** Built a custom Byte-Pair Encoding (BPE) tokenizer from scratch with an 8000-token vocabulary, benchmarked alongside HuggingFace's Rust-based implementations.
* **Large-Scale Data Curation:** Engineered an end-to-end data pipeline to extract, clean, and filter a 96GB StackOverflow XML dump, yielding a high-quality dataset of 25,000 error-explanation pairs.
* **Cloud GPU Training:** Trained on a Kaggle T4 GPU, successfully achieving a validation loss of 2.11 and a perplexity of 8.36. 
* **Semantic Prompting:** Designed a structured prompt format using semantic boundary tokens (`<ERROR>`, `<EXPLANATION>`) to cleanly separate inputs and outputs during inference.
* **FastAPI Ready:** Designed to be easily integrated into a FastAPI backend for real-time error explanation serving.

## Training Results
Here are the training and validation loss curves from our Kaggle T4 session, achieving a minimum validation loss of ~2.11!
![Training Curves](kaggle_training_curves.png)

## Project Structure
* **`model.py`**: The PyTorch Transformer implementation. 
* **`BPEtokenizer.py` / `FastTokenizer.py`**: Custom from-scratch BPE tokenizer implementation.
* **`train.py` & `Visualizer.py`**: The custom training loop, dynamic matplotlib learning curve visualization, and validation metrics. 
* **`inference.py`**: The generation script utilizing semantic boundary tokens and top-k sampling.
* **`extract.py`**: The heavy-lifting data extraction script used against the 96GB StackOverflow dump.

## How to Run

### Setup
Install the necessary dependencies:
```bash
pip install torch matplotlib jupyter
```

### inference
To generate an explanation for an error using the trained model (`best_model.pt`):
```bash
python inference.py
```

### Training
To train the model from scratch (configured for GPU/Kaggle environments):
```bash
python train.py
```
