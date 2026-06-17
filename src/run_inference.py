"""
Script: Run Inference
Description: Loads pre-trained CatBoost models and pre-computed embeddings to 
             classify tweets by severity and narrative.
"""

import pandas as pd
import numpy as np
import catboost as cb
import os
import logging
import sys

# --- CONFIGURATION ---
BASE_PROJECT_PATH = "."  # Adjust if running from a different directory
RESULTS_FOLDER = os.path.join(BASE_PROJECT_PATH, "Results")

# Input/Output Files
EMBEDDINGS_FILE = os.path.join(RESULTS_FOLDER, "tweet_embeddings.csv")
OUTPUT_FILE = os.path.join(RESULTS_FOLDER, "final_inference_results.csv")

# Model Paths
SEVERITY_MODEL_PATH = os.path.join(RESULTS_FOLDER, "catboost_tweet_multiclass_model_tuned.cbm")
NARRATIVE_MODEL_PATH = os.path.join(RESULTS_FOLDER, "catboost_narrative_model.cbm")

# Narrative Mapping
# Note: The model predicts integers 0-12, we map them back to A-M.
INV_NARRATIVE_MAP = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 
    6: 'G', 7: 'H', 8: 'I', 9: 'J', 10: 'K', 11: 'L', 12: 'M'
}

# Threshold for binary classification (Clean vs Disinfo)
SEVERITY_THRESHOLD = 0.5 

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    # 1. Check for required files
    if not os.path.exists(EMBEDDINGS_FILE):
        logging.error(f"FATAL: Embeddings file not found at {EMBEDDINGS_FILE}")
        logging.error("Please run 'src/create_embeddings_from_text.py' first.")
        sys.exit(1)

    if not os.path.exists(SEVERITY_MODEL_PATH) or not os.path.exists(NARRATIVE_MODEL_PATH):
        logging.error("FATAL: One or more model files are missing in 'Results/'.")
        sys.exit(1)

    # 2. Load Data (Embeddings)
    logging.info(f"Loading embeddings from {EMBEDDINGS_FILE}...")
    try:
        df = pd.read_csv(EMBEDDINGS_FILE)
    except Exception as e:
        logging.error(f"Error reading embeddings CSV: {e}")
        sys.exit(1)

    if 'tweet_id' not in df.columns:
        logging.error("FATAL: 'tweet_id' column missing in embeddings file.")
        sys.exit(1)

    # Separate IDs from Features
    tweet_ids = df['tweet_id']
    
    # Drop non-feature columns (tweet_id and original text if present)
    # The models were trained strictly on 'emb_0'...'emb_1023'
    feature_cols = [c for c in df.columns if c.startswith('emb_')]
    if not feature_cols:
         logging.error("FATAL: No embedding columns (starting with 'emb_') found.")
         sys.exit(1)
         
    X = df[feature_cols]
    logging.info(f"Data loaded: {len(df)} samples with {len(feature_cols)} features.")

    # 3. Load Severity Model (Model A)
    logging.info("Loading Severity Model...")
    severity_model = cb.CatBoostClassifier()
    severity_model.load_model(SEVERITY_MODEL_PATH)

    # 4. Predict Severity
    logging.info("Predicting Disinformation Severity...")
    # Predict probabilities for class 1 (Disinformation)
    # Assuming standard binary output from the "tuned" model context:
    severity_probs = severity_model.predict_proba(X)[:, 1]
    
    # Apply threshold
    is_disinfo = (severity_probs >= SEVERITY_THRESHOLD).astype(int)
    
    # 5. Load Narrative Model (Model B)
    logging.info("Loading Narrative Specialist Model...")
    narrative_model = cb.CatBoostClassifier()
    narrative_model.load_model(NARRATIVE_MODEL_PATH)

    # 6. Predict Narratives (Conditional)
    # We only predict narratives for tweets flagged as disinformation (is_disinfo == 1)
    disinfo_indices = np.where(is_disinfo == 1)[0]
    
    logging.info(f"Identified {len(disinfo_indices)} potential disinformation tweets. Predicting narratives...")

    # Initialize columns with defaults
    narrative_predictions = ["NA"] * len(df)
    narrative_probs = [0.0] * len(df)

    if len(disinfo_indices) > 0:
        X_disinfo = X.iloc[disinfo_indices]
        
        # Predict classes (returns integers 0-12)
        narr_preds_raw = narrative_model.predict(X_disinfo).flatten()
        
        # Predict confidence (max probability of the predicted class)
        narr_probs_all = narrative_model.predict_proba(X_disinfo)
        narr_confidences = np.max(narr_probs_all, axis=1)

        # Map back to strings and assign
        for idx, raw_pred, conf in zip(disinfo_indices, narr_preds_raw, narr_confidences):
            # raw_pred might be a float or int depending on catboost version
            class_int = int(raw_pred) 
            narrative_label = INV_NARRATIVE_MAP.get(class_int, "Unknown")
            
            narrative_predictions[idx] = narrative_label
            narrative_probs[idx] = conf

    # 7. Compile Results
    results_df = pd.DataFrame({
        'tweet_id': tweet_ids,
        'is_disinformation': is_disinfo,
        'severity_probability': severity_probs,
        'predicted_narrative': narrative_predictions,
        'narrative_confidence': narrative_probs
    })

    # 8. Save
    results_df.to_csv(OUTPUT_FILE, index=False)
    logging.info(f"✅ Inference complete. Results saved to: {OUTPUT_FILE}")
    
    # Summary stats
    n_disinfo = results_df['is_disinformation'].sum()
    logging.info(f"Summary: {n_disinfo} ({n_disinfo/len(df):.1%}) classified as disinformation.")
    if n_disinfo > 0:
        top_narrative = results_df[results_df['predicted_narrative'] != 'NA']['predicted_narrative'].mode()[0]
        logging.info(f"Most common narrative: {top_narrative}")

if __name__ == "__main__":
    main()