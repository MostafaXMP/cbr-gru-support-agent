# 🤖 TechSupportIQ: Automated Troubleshooting Agent

A hybrid AI system for automated IT support ticket resolution, combining **Case-Based Reasoning (CBR)** with a **GRU Seq2Seq generative model** — with a Streamlit web interface for real-time interaction.

---

## 📌 Overview

TechSupportIQ addresses the challenge of automating responses to technical support tickets. Rather than relying on a single model, it uses two complementary AI approaches:

| Model | Approach | Best For |
|---|---|---|
| **CBR (k-NN)** | Retrieval-based — finds the most similar past ticket | Well-documented, recurring issues |
| **GRU Seq2Seq** | Generative — produces a novel answer word by word | Unique or unseen problems |

The system also supports a **Hybrid Comparison** mode, displaying both models' outputs side by side so agents can choose the best response.

---

## 🗂️ Project Structure

```
├── GRU_CBR_Final_Project.ipynb   # Core training notebook (GRU + CBR models)
├── GUI_.ipynb                    # Streamlit app generation notebook
├── app.py                        # Streamlit web application (auto-generated)
│
├── encoder_model.h5              # Saved GRU encoder (inference)
├── decoder_model.h5              # Saved GRU decoder (inference)
├── training_model.h5             # Full training model (optional)
├── input_tokenizer.pkl           # Encoder tokenizer
├── output_tokenizer.pkl          # Decoder tokenizer
│
├── cbr_vectorizer.pkl            # TF-IDF vectorizer
├── cbr_knn_model.pkl             # Fitted k-NN model
├── cbr_encoder.pkl               # OneHotEncoder for queue categories
└── cbr_database.pkl              # Case base (pickled DataFrame)
```

> **Note:** The dataset file (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`) and all `.h5`/`.pkl` model files are not included in this repository due to size. See [Setup](#-setup--installation) for instructions.

---

## ✨ Features

- **Hybrid CBR Retrieval** — combines TF-IDF text similarity with one-hot encoded ticket category (queue) for smarter case matching
- **GRU Seq2Seq with Attention** — encoder-decoder architecture with additive attention for context-aware answer generation
- **Three Inference Modes** — CBR only, GRU only, or side-by-side hybrid comparison
- **Dynamic Case Base Updates** — the `retain_new_case()` function allows the CBR model to learn new cases on the fly by re-fitting the k-NN index
- **Human-in-the-Loop Revision** — `revise_solution()` lets agents correct AI responses before storing them
- **Feedback UI** — thumbs up/down rating system in the Streamlit chat interface
- **Streamlit Chat Interface** — conversational UI with persistent message history and queue category selector

---

## 🧠 Model Architecture

### GRU Seq2Seq

```
Input Text → Embedding (100d) → GRU Encoder (256d)
                                     ↓ hidden state + all outputs
Target (shifted) → Embedding → GRU Decoder (256d)
                                     ↓
                          Additive Attention (over encoder outputs)
                                     ↓
                          Concat(decoder_out, context_vector) → Dense(softmax)
```

- **Embedding dim:** 100
- **Latent dim:** 256
- **Max input length:** 64 tokens
- **Max output length:** 59 tokens
- **Optimizer:** Adam | **Loss:** Sparse Categorical Crossentropy
- **Early stopping:** patience = 3 on `val_loss`

### CBR (Hybrid k-NN)

```
Query Text → TF-IDF (5000 features, 1-2 ngrams)  ─┐
Query Queue → OneHotEncoder                        ─┴→ hstack → k-NN (cosine, k=5)
```

- Retrieves top-k similar past tickets from the case base
- Similarity score = `(1 - cosine_distance) × 100`

---

## 📊 Dataset

The project uses a **multi-language IT support ticket dataset** filtered to English entries.

- ~16,300 training samples | remaining samples used for testing
- Key columns used: `subject`, `body`, `answer`, `queue`, `type`
- Preprocessing: contraction expansion, HTML tag removal, custom stopword list, lemmatization

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/TechSupportIQ.git
cd TechSupportIQ
```

### 2. Install dependencies

```bash
pip install streamlit tensorflow scikit-learn pandas numpy nltk scipy
```

### 3. Download NLTK data

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 4. Train the models

Open and run all cells in `GRU_CBR_Final_Project.ipynb`. This will:
- Preprocess the dataset
- Train the GRU Seq2Seq model
- Train the CBR k-NN model
- Save all required `.h5` and `.pkl` files to the project directory

> Requires the dataset CSV file in the same directory as the notebook.

### 5. Launch the app

```bash
streamlit run app.py
```

Or run the `GUI_.ipynb` notebook which auto-generates and launches `app.py`.

---

## 🖥️ Using the App

1. **Select a mode** from the sidebar:
   - `CBR (Memory)` — retrieves the most similar past case
   - `GRU (AI Generation)` — generates a novel solution
   - `Hybrid Comparison` — shows both results side by side

2. **Select a ticket queue** (category) from the sidebar dropdown

3. **Type your issue** in the chat input and press Enter

4. **Rate the response** using the feedback expander (👍 retain / 👎 edit)

---

## 📁 Saved Artifacts

After running the training notebook, the following files are generated:

| File | Description |
|---|---|
| `encoder_model.h5` | GRU encoder for inference |
| `decoder_model.h5` | GRU decoder with attention for inference |
| `input_tokenizer.pkl` | Tokenizer fitted on input (ticket) text |
| `output_tokenizer.pkl` | Tokenizer fitted on output (answer) text |
| `cbr_vectorizer.pkl` | TF-IDF vectorizer fitted on case base |
| `cbr_knn_model.pkl` | Fitted k-NN model |
| `cbr_encoder.pkl` | OneHotEncoder for queue categories |
| `cbr_database.pkl` | Full case base DataFrame |

---

## 🔧 Key Functions

| Function | Location | Description |
|---|---|---|
| `clean_text(text)` | Both notebooks | Preprocessing: lowercasing, contraction expansion, stopword removal, lemmatization |
| `get_hybrid_cbr_solutions(query, queue, k)` | Training notebook | Returns top-k similar cases using hybrid TF-IDF + queue features |
| `decode_batch_attention(input_seqs)` | Training notebook | Batch inference using the GRU decoder with greedy decoding |
| `retain_new_case(text, queue, solution)` | Training notebook | Adds a new case and re-fits the CBR model dynamically |
| `revise_solution(retrieved_case, human_edit)` | Training notebook | Replaces an AI-suggested solution with a human correction |
| `get_cbr_response(query, queue)` | `app.py` | Single-query CBR wrapper for Streamlit |
| `get_gru_response(input_text)` | `app.py` | Single-query GRU wrapper for Streamlit |

---

## 🛠️ Requirements

- Python 3.10+
- TensorFlow 2.x
- scikit-learn
- pandas, numpy
- NLTK
- scipy
- streamlit
- pickle (standard library)

---

## 🚀 Future Improvements

- Replace greedy decoding with beam search for better GRU output quality
- Add BLEU/ROUGE evaluation metrics
- Persist case base updates to disk after feedback submission
- Deploy to Streamlit Cloud or HuggingFace Spaces
- Add multilingual support (the dataset contains non-English tickets that are currently filtered out)

---

## 📄 License

This project was developed as an academic final project. Please check with your institution's policies before reuse or redistribution.
