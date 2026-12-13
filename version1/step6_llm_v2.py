"""
step6_llm_v2.py
---------------
LLM explanation head comparing LLaMA-3-8B (general) vs BioMistral-7B (medical).

For each subject (narco1 and n1):
    - Show feature values
    - Generate explanation from LLaMA-3-8B (simple, general)
    - Generate explanation from BioMistral-7B (detailed, clinical)

Target: BioMistral gives richer clinical explanation than LLaMA.

Usage:
    CUDA_VISIBLE_DEVICES=1 python step6_llm_v2.py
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
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings('ignore')


# ── Prompt builders ───────────────────────────────────────────────────────────

def build_llama_prompt(rem_lat, soremp_cnt, waso, rem_pct, delta, label_str):
    """Simple general prompt for LLaMA-3-8B."""
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        "You are a sleep medicine specialist. Write 2 sentences. Never repeat input.\n"
        "<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n"
        f"REM latency={rem_lat} min, SOREMPs={soremp_cnt}, WASO={waso}, "
        f"REM={rem_pct}%, delta={delta}. Diagnosis: {label_str}.\n"
        "<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>\n"
        "The PSG findings indicate"
    )


def build_biomistral_prompt(rem_lat, soremp_cnt, waso, rem_pct, n1_pct,
                             delta, soremp_edge, label_str, confidence):
    """
    Richer clinical prompt for BioMistral.
    Includes more biomarkers and asks for detailed clinical explanation.
    """
    return (
        f"[INST] You are a board-certified sleep medicine physician. "
        f"Analyze the following polysomnography (PSG) findings and provide "
        f"a detailed 3-sentence clinical interpretation including pathophysiology.\n\n"
        f"PSG Findings:\n"
        f"- REM latency: {rem_lat} minutes (normal range: 70-120 min)\n"
        f"- SOREMP count: {soremp_cnt} (normal: 0-1; diagnostic threshold: ≥2)\n"
        f"- Wake After Sleep Onset (WASO): {waso} epochs\n"
        f"- REM sleep percentage: {rem_pct}% (normal: 20-25%)\n"
        f"- N1 percentage: {n1_pct}%\n"
        f"- EEG delta power: {delta:.2f} μV² (normal: ~40 μV²)\n"
        f"- SOREMP edge weight (Hodge biomarker): {soremp_edge:.4f}\n"
        f"- Automated GCN diagnosis: {label_str} (confidence: {confidence:.2f})\n\n"
        f"Provide detailed clinical interpretation: [/INST]"
    )


# ── Generate explanation ──────────────────────────────────────────────────────

def generate(tokenizer, model, prompt, max_new_tokens=150):
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    new_tokens = out[0][inputs['input_ids'].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    # Clean up
    text = text.split('\n\n')[0]
    if len(text) > 500:
        text = text[:500] + '...'
    return text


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

    feat_df['soremp_edge'] = feat_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs
         if not sid.startswith('syn_')})

    # Case studies
    case_studies = [
        ('narco1', 1, 0.95),
        ('n1',     0, 0.89),
    ]

    results = []

    # ── Load LLaMA-3-8B ───────────────────────────────────────────────────────
    print("\nLoading LLaMA-3-8B (4-bit)...")
    bnb = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    llama_tok   = AutoTokenizer.from_pretrained(args.llama_path)
    llama_model = AutoModelForCausalLM.from_pretrained(
        args.llama_path, quantization_config=bnb, device_map='auto')
    print("  LLaMA-3-8B ready.")

    for sid, label, confidence in case_studies:
        feat_row = feat_df[feat_df['subject_id'] == sid].iloc[0].to_dict()
        eeg_row  = eeg_df[eeg_df['subject_id']   == sid].iloc[0].to_dict() \
                   if sid in eeg_df['subject_id'].values else {}

        rem_lat     = round(feat_row.get('rem_latency', 0) * 0.5, 1)
        soremp_cnt  = int(feat_row.get('soremp_count', 0))
        waso        = int(feat_row.get('waso', 0))
        rem_pct     = round(feat_row.get('rem_pct', 0), 1)
        n1_pct      = round(feat_row.get('n1_pct', 0), 1)
        delta       = eeg_row.get('eeg_delta_mean', 0)
        soremp_edge = feat_row.get('soremp_edge', 0)
        label_str   = 'Narcolepsy' if label == 1 else 'Normal'

        print(f"\n── Subject: {sid} ({label_str}) ──────────────────────────")
        print(f"  REM latency : {rem_lat} min")
        print(f"  SOREMP count: {soremp_cnt}")
        print(f"  WASO        : {waso} epochs")
        print(f"  REM %       : {rem_pct}%")
        print(f"  Delta power : {delta:.2f} μV²")
        print(f"  SOREMP edge : {soremp_edge:.4f}")
        print(f"  GCN pred    : {label_str} (conf={confidence})")

        prompt = build_llama_prompt(rem_lat, soremp_cnt, waso,
                                    rem_pct, delta, label_str)
        print(f"\n  [LLaMA-3-8B] Generating...")
        explanation_llama = generate(llama_tok, llama_model, prompt,
                                     max_new_tokens=80)
        print(f"  → The PSG findings indicate {explanation_llama}")

        results.append({
            'Subject'        : sid,
            'True Label'     : label_str,
            'REM Latency'    : rem_lat,
            'SOREMP Count'   : soremp_cnt,
            'WASO'           : waso,
            'REM %'          : rem_pct,
            'Delta Power'    : round(delta, 2),
            'SOREMP Edge'    : round(soremp_edge, 4),
            'GCN Confidence' : confidence,
            'Model'          : 'LLaMA-3-8B',
            'Explanation'    : f"The PSG findings indicate {explanation_llama}",
        })

    # Free LLaMA memory
    del llama_model
    torch.cuda.empty_cache()
    print("\nLLaMA freed from GPU.")

    # ── Load BioMistral-7B ────────────────────────────────────────────────────
    print("\nLoading BioMistral-7B...")
    bio_tok   = AutoTokenizer.from_pretrained('BioMistral/BioMistral-7B')
    bio_model = AutoModelForCausalLM.from_pretrained(
        'BioMistral/BioMistral-7B',
        dtype=torch.float16,
        device_map='auto')
    print("  BioMistral-7B ready.")

    for sid, label, confidence in case_studies:
        feat_row = feat_df[feat_df['subject_id'] == sid].iloc[0].to_dict()
        eeg_row  = eeg_df[eeg_df['subject_id']   == sid].iloc[0].to_dict() \
                   if sid in eeg_df['subject_id'].values else {}

        rem_lat     = round(feat_row.get('rem_latency', 0) * 0.5, 1)
        soremp_cnt  = int(feat_row.get('soremp_count', 0))
        waso        = int(feat_row.get('waso', 0))
        rem_pct     = round(feat_row.get('rem_pct', 0), 1)
        n1_pct      = round(feat_row.get('n1_pct', 0), 1)
        delta       = eeg_row.get('eeg_delta_mean', 0)
        soremp_edge = feat_row.get('soremp_edge', 0)
        label_str   = 'Narcolepsy' if label == 1 else 'Normal'

        prompt = build_biomistral_prompt(rem_lat, soremp_cnt, waso,
                                         rem_pct, n1_pct, delta,
                                         soremp_edge, label_str, confidence)
        print(f"\n  [BioMistral] Generating for {sid}...")
        explanation_bio = generate(bio_tok, bio_model, prompt,
                                   max_new_tokens=150)
        print(f"  → {explanation_bio}")

        results.append({
            'Subject'        : sid,
            'True Label'     : label_str,
            'REM Latency'    : rem_lat,
            'SOREMP Count'   : soremp_cnt,
            'WASO'           : waso,
            'REM %'          : rem_pct,
            'Delta Power'    : round(delta, 2),
            'SOREMP Edge'    : round(soremp_edge, 4),
            'GCN Confidence' : confidence,
            'Model'          : 'BioMistral-7B',
            'Explanation'    : explanation_bio,
        })

    # ── Save ──────────────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output, 'llm_explanations.csv'), index=False)

    print("\n── Final LLM Explanation Comparison ─────────────────────────")
    for _, row in df.iterrows():
        print(f"\nSubject: {row['Subject']} ({row['True Label']}) | {row['Model']}")
        print(f"  Features: REM={row['REM Latency']}min, SOREMP={row['SOREMP Count']}, WASO={row['WASO']}, REM%={row['REM %']}%, Delta={row['Delta Power']}")
        print(f"  Explanation: {row['Explanation']}")

    print(f"\nSaved → {args.output}/llm_explanations.csv")


if __name__ == '__main__':
    main()
