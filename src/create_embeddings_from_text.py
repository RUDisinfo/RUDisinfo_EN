"""
Script: Create Embeddings from Text
Description: Generates 1024-dimensional vector embeddings for tweets using the 
             'mixedbread-ai/deepset-mxbai-embed-de-large-v1' transformer model.
             The script processes batched CSV inputs and outputs a single embeddings file.
"""

import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
import logging
import os
import sys
import numpy as np

# --- CONFIGURATION ---
BASE_PROJECT_PATH = "." # Adjust as needed

# Input Data Configuration
# Folder containing the batch CSV files
DATA_FOLDER = os.path.join(BASE_PROJECT_PATH, "ClassifiedData") 

# Output Configuration
RESULTS_FILE = os.path.join(BASE_PROJECT_PATH, "Results", "tweet_embeddings.csv")
EMBEDDING_MODEL_SAVE_PATH = os.path.join(BASE_PROJECT_PATH, "Results", "embedding_model")

# Column Mapping
TEXT_COLUMN = "original_tweet_text"  # The text to embed
ID_COLUMN = "tweet_id"             # The unique identifier

# Model Parameters
EMBEDDING_MODEL_NAME = "mixedbread-ai/deepset-mxbai-embed-de-large-v1"
# 512 is the maximum context window for this specific BERT-based model.
# Texts longer than this will be truncated.
TOKENIZER_MAX_LENGTH = 512
# Batch size of 32 is optimized for 16GB VRAM; reduce to 16 if OOM errors occur.
BATCH_SIZE = 32

def reset_results_file():
    """Deletes the results file to start a fresh run."""
    if os.path.exists(RESULTS_FILE):
        os.remove(RESULTS_FILE)
        logging.info(f"Removed existing results file: '{RESULTS_FILE}'.")

# --- DATA LOADING (Updated for CSV Batches) ---
def load_data_from_folder(folder_path):
    """
    Loads all CSV files from a specific folder and concatenates them.
    
    Args:
        folder_path (str): Path to directory containing batch CSVs.
        
    Returns:
        pd.DataFrame: Combined dataframe or empty frame if no files found.
    """
    if not os.path.exists(folder_path):
        logging.error(f"Folder not found: {folder_path}")
        return pd.DataFrame()

    prediction_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    
    if not prediction_files:
        logging.warning(f"No CSV files found in {folder_path}")
        return pd.DataFrame()

    logging.info(f"Found {len(prediction_files)} files. Loading batches...")
    
    # List comprehension to read all files
    df_list = []
    for f in prediction_files:
        file_path = os.path.join(folder_path, f)
        try:
            df_batch = pd.read_csv(file_path)
            df_list.append(df_batch)
        except Exception as e:
            logging.error(f"Error reading file {f}: {e}")

    if not df_list:
        return pd.DataFrame()

    all_predictions = pd.concat(df_list, ignore_index=True)
    logging.info(f"Successfully loaded {len(prediction_files)} files with a total of {all_predictions.shape[0]} rows.")
    return all_predictions

# --- EMBEDDING GENERATION ---
def generate_embeddings(texts, tokenizer, model, device, batch_size, max_length):
    """
    Generates dense vector embeddings for a list of texts using a Transformer model.
    
    Implements Mean Pooling: Averages token embeddings while accounting for the 
    attention mask (ignoring padding tokens) to create a single sentence vector.

    Args:
        texts (List[str]): Input texts to embed.
        tokenizer: Pre-trained HuggingFace tokenizer.
        model: Pre-trained HuggingFace model.
        device: Torch device (CPU/CUDA/MPS).
        batch_size (int): Number of texts to process simultaneously.
        max_length (int): Truncation length for tokenization.

    Returns:
        np.ndarray: Matrix of shape (n_samples, embedding_dim).
    """
    model.eval()
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        # Ensure all items in the batch are strings and handle NaNs
        batch_texts = [str(t) if pd.notna(t) else "" for t in batch_texts]
        
        # Tokenize
        encoded_input = tokenizer(
            batch_texts, padding=True, truncation=True, return_tensors='pt', max_length=max_length
        ).to(device)
        
        with torch.no_grad():
            model_output = model(**encoded_input)
            token_embeddings = model_output.last_hidden_state
            
            # Mean Pooling
            input_mask_expanded = encoded_input['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            sentence_embeddings = sum_embeddings / sum_mask

        all_embeddings.append(sentence_embeddings.cpu().numpy())
        
        # Logging progress
        current_batch = i // batch_size + 1
        total_batches = (len(texts) + batch_size - 1) // batch_size
        if current_batch % 10 == 0 or current_batch == total_batches:
            logging.info(f"Embedded batch {current_batch} / {total_batches}")

    if not all_embeddings:
        return np.array([])
    
    return np.concatenate(all_embeddings, axis=0)

# --- MAIN ---
def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # 1. Reset results file if needed
    reset_results_file()

    # 2. Load data from folder
    df = load_data_from_folder(DATA_FOLDER)
    
    if df.empty:
        logging.error("FATAL: Loaded data is empty. Exiting.")
        return

    # 3. Device selection 
    # Logic: Prioritize Apple Metal (MPS) > NVidia (CUDA) > CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logging.info("Using Apple MPS (Metal Performance Shaders) acceleration.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        logging.info("Using NVIDIA CUDA acceleration.")
    else:
        device = torch.device("cpu")
        logging.info("Using CPU (Warning: This will be slow).")

    logging.info(f"Using device: {device.type} for embedding generation.")
    
    # 4. Load Embedding Model and Tokenizer
    try:
        logging.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
        embedding_model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME)
        embedding_model.to(device)
        logging.info("Embedding model and tokenizer loaded successfully.")
    except Exception as e:
        logging.error(f"FATAL: Could not load embedding model/tokenizer: {e}. Exiting.")
        sys.exit(1)

    # 5. Generate embeddings
    logging.info(f"Generating embeddings for column: '{TEXT_COLUMN}'")
    
    # Check if column exists
    if TEXT_COLUMN not in df.columns:
        logging.error(f"FATAL: Column '{TEXT_COLUMN}' not found in data. Columns are: {df.columns.tolist()}")
        return

    texts_to_embed = df[TEXT_COLUMN].fillna("").tolist()
    
    embeddings = generate_embeddings(
        texts=texts_to_embed,
        tokenizer=tokenizer,
        model=embedding_model,
        device=device,
        batch_size=BATCH_SIZE,
        max_length=TOKENIZER_MAX_LENGTH
    )
    
    logging.info(f"Generated {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1] if len(embeddings.shape) > 1 else 0}.")

    # 6. Create Results DataFrame
    logging.info(f"Saving embeddings to '{RESULTS_FILE}'")
    
    # Create DataFrame for embeddings
    embedding_df = pd.DataFrame(embeddings)
    embedding_df.columns = [f"emb_{i}" for i in range(embeddings.shape[1])]
    
    # Insert the ID column at the start
    if ID_COLUMN in df.columns:
        embedding_df.insert(0, ID_COLUMN, df[ID_COLUMN])
    else:
        logging.warning(f"ID Column '{ID_COLUMN}' not found. Saving embeddings without IDs.")

    # 7. Save to CSV
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True) # Ensure results folder exists
    embedding_df.to_csv(RESULTS_FILE, index=False)
    logging.info("Script finished successfully.")

    # 8. Cache model locally for future use
    logging.info(f"Saving embedding model to '{EMBEDDING_MODEL_SAVE_PATH}'...")
    os.makedirs(EMBEDDING_MODEL_SAVE_PATH, exist_ok=True)
    tokenizer.save_pretrained(EMBEDDING_MODEL_SAVE_PATH)
    embedding_model.save_pretrained(EMBEDDING_MODEL_SAVE_PATH)
    logging.info(f"✅ Embedding model saved successfully.")

if __name__ == "__main__":
    main()