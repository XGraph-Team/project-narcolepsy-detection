"""
step6_llm_explanation.py
------------------------
LLM explanation head for narcolepsy detection.
Compares LLaMA-3-8B (general) vs BioMedLM (medical) explanations.

For each subject (narco1 and n1):
    1. Load clinical features + GCN prediction
    2. Build structured prompt
    3. Generate explanation from both LLMs
    4. Save comparison table

Usage:
    CUDA_VISIBLE_DEVICES=1 python step6_llm_explanation.py
                            --features features.csv
                            --eeg eeg_features.csv
                            --graphs augmented_graphs_hodge.pkl
                            --llama_path /data/tyr17/Bit_flip/llama3-8b/models--meta-llama--Meta-Llama-3-8B/snapshots/8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920
                            --output results/
"""

import os
import argparse
import pickle
import torch
import pandas as pd
import numpy as np
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          pipeline, BitsAndBytesConfig)
import warnings
warnings.filterwarnings('ignore')


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_prompt(subject_id, features, eeg_features, prediction,
                 confidence, model_type='general'):
    """
    Build clinical prompt for LLM explanation.
    model_type: 'general' for LLaMA, 'medical' for BioMedLM
    """
    label_str = "Narcolepsy" if prediction == 1 else "Normal"

    # Key features
    rem_lat    = round(features.get('rem_latency', 0) * 0.5, 1)  # convert epochs to minutes
    soremp_cnt = int(features.get('soremp_count', 0))
    waso       = int(features.get('waso', 0))
    rem_pct    = round(features.get('rem_pct', 0), 1)
    n1_pct     = round(features.get('n1_pct', 0), 1)
    soremp_edge= round(features.get('soremp_edge', 0), 4)
    delta      = round(eeg_features.get('eeg_delta_mean', 0), 2)

    if model_type == 'medical':
        prompt = f"""You are a clinical sleep medicine expert. Analyze the following polysomnography (PSG) findings and provide a brief clinical explanation for the diagnosis.

Patient PSG findings:
- REM latency: {rem_lat} minutes (normal: ~85 min)
- SOREMP count: {soremp_cnt} (normal: 0-1)
- WASO (wake after sleep onset): {waso} epochs
- REM percentage: {rem_pct}%
- N1 percentage: {n1_pct}%
- Direct W/N1→REM transition probability (Hodge SOREMP edge): {soremp_edge}
- EEG delta power: {delta} μV² (normal: ~40 μV²)
- GCN model prediction: {label_str} (confidence: {confidence:.2f})

Provide a 2-3 sentence clinical explanation for this diagnosis based on the PSG findings above.

Clinical explanation:"""

    else:  # general LLM - LLaMA-3
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a medical assistant specializing in sleep disorders. Provide brief clinical explanations based on sleep study data.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
A patient's sleep study shows: REM latency={rem_lat} minutes, SOREMP count={soremp_cnt}, WASO={waso} epochs, REM%={rem_pct}, delta power={delta} μV². The automated diagnosis is {label_str} with confidence {confidence:.2f}. Explain this diagnosis in 2-3 clinical sentences.<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

    return prompt


# ── Load models ───────────────────────────────────────────────────────────────

def load_llama(model_path, device='cuda'):
    """Load LLaMA-3-8B with 4-bit quantization to save GPU memory."""
    print("  Loading LLaMA-3-8B...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map='auto',
    )
    print("  LLaMA-3-8B loaded.")
    return tokenizer, model


def load_biomedlm(device='cuda'):
    """Load BioMedLM 2.7B."""
    print("  Loading BioMedLM...")
    tokenizer = AutoTokenizer.from_pretrained('stanford-crfm/BioMedLM')
    model     = AutoModelForCausalLM.from_pretrained(
        'stanford-crfm/BioMedLM',
        torch_dtype=torch.float16,
        device_map='auto',
    )
    print("  BioMedLM loaded.")
    return tokenizer, model


# ── Generate explanation ──────────────────────────────────────────────────────

def generate_explanation(tokenizer, model, prompt, max_new_tokens=150):
    """Generate explanation from LLM."""
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only new tokens
    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    explanation = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Clean up
    explanation = explanation.strip()
    explanation = explanation.split('\n\n')[0]  # take first paragraph
    if len(explanation) > 400:
        explanation = explanation[:400] + '...'

    return explanation


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features',   default='features.csv')
    parser.add_argument('--eeg',        default='eeg_features.csv')
    parser.add_argument('--graphs',     default='augmented_graphs_hodge.pkl')
    parser.add_argument('--llama_path', default='/data/tyr17/Bit_flip/llama3-8b/models--meta-llama--Meta-Llama-3-8B/snapshots/8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920')
    parser.add_argument('--output',     default='results')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load features
    feat_df = pd.read_csv(args.features)
    eeg_df  = pd.read_csv(args.eeg)

    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)

    # Add soremp_edge
    feat_df['soremp_edge'] = feat_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs
         if not sid.startswith('syn_')})

    # Case studies: narco1 (narcolepsy) and n1 (normal)
    case_studies = [
        ('narco1', 1, 0.95),   # subject_id, true_label, GCN confidence
        ('n1',     0, 0.89),
    ]

    results = []

    # ── Load LLaMA ────────────────────────────────────────────────────────────
    print("\nLoading LLaMA-3-8B...")
    llama_tok, llama_model = load_llama(args.llama_path)

    for sid, label, confidence in case_studies:
        feat_row = feat_df[feat_df['subject_id'] == sid].iloc[0].to_dict()
        eeg_row  = eeg_df[eeg_df['subject_id']   == sid].iloc[0].to_dict() \
                   if sid in eeg_df['subject_id'].values else {}

        prompt = build_prompt(sid, feat_row, eeg_row, label,
                             confidence, model_type='general')
        print(f"\n  Generating LLaMA explanation for {sid}...")
        explanation = generate_explanation(llama_tok, llama_model, prompt)
        results.append({
            'Subject'    : sid,
            'True Label' : 'Narcolepsy' if label == 1 else 'Normal',
            'Model'      : 'LLaMA-3-8B',
            'Explanation': explanation,
        })
        print(f"  → {explanation[:100]}...")

    # Free LLaMA memory
    del llama_model
    torch.cuda.empty_cache()

    # ── Load BioMedLM ─────────────────────────────────────────────────────────
    print("\nLoading BioMedLM...")
    bio_tok, bio_model = load_biomedlm()

    for sid, label, confidence in case_studies:
        feat_row = feat_df[feat_df['subject_id'] == sid].iloc[0].to_dict()
        eeg_row  = eeg_df[eeg_df['subject_id']   == sid].iloc[0].to_dict() \
                   if sid in eeg_df['subject_id'].values else {}

        prompt = build_prompt(sid, feat_row, eeg_row, label,
                             confidence, model_type='medical')
        print(f"\n  Generating BioMedLM explanation for {sid}...")
        explanation = generate_explanation(bio_tok, bio_model, prompt)
        results.append({
            'Subject'    : sid,
            'True Label' : 'Narcolepsy' if label == 1 else 'Normal',
            'Model'      : 'BioMedLM',
            'Explanation': explanation,
        })
        print(f"  → {explanation[:100]}...")

    # ── Save results ──────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output, 'llm_explanations.csv'), index=False)

    print("\n── LLM Explanation Comparison ───────────────────────────────")
    for _, row in df.iterrows():
        print(f"\nSubject: {row['Subject']} ({row['True Label']}) | Model: {row['Model']}")
        print(f"  {row['Explanation']}")

    print(f"\nSaved to {args.output}/llm_explanations.csv")


if __name__ == '__main__':
    main()
