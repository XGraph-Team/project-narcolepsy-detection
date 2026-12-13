"""
step6_llm_v3.py
---------------
Fixed LLM explanation script:
- LLaMA-3-8B: short, 2-sentence simple explanation
- BioMistral-7B: longer, detailed medical explanation
- Clean text output (no garbage)
- Correct diagnosis-guided prompts

Usage:
    CUDA_VISIBLE_DEVICES=1 python step6_llm_v3.py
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
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings('ignore')


# ── Text cleaner ──────────────────────────────────────────────────────────────

def clean_text(text, max_sentences=2):
    """Keep only first N sentences, remove garbage."""
    import re
    # Remove non-ASCII garbage
    text = text.encode('ascii', errors='ignore').decode('ascii')
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    # Take first N sentences only
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return ' '.join(sentences[:max_sentences])


# ── Prompts ───────────────────────────────────────────────────────────────────

def build_llama_prompt(rem_lat, soremp_cnt, waso, rem_pct, label_str):
    """Short 2-sentence prompt for LLaMA-3-8B."""
    if label_str == 'Narcolepsy':
        context = f"REM latency is very short ({rem_lat} min), {soremp_cnt} SOREMPs detected, consistent with narcolepsy."
    else:
        context = f"REM latency is normal ({rem_lat} min), SOREMP count is low ({soremp_cnt}), consistent with normal sleep."

    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        "You are a sleep physician. Write exactly 2 short clear sentences "
        "supporting the given diagnosis based on PSG data. No extra text.<|eot_id|>\n"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"Diagnosis: {label_str}. PSG: {context} WASO={waso}, REM%={rem_pct}%.\n"
        "<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>\n"
        "This patient"
    )


def build_biomistral_prompt(rem_lat, soremp_cnt, waso, rem_pct,
                             n1_pct, delta, soremp_edge, label_str, confidence):
    """Detailed clinical prompt for BioMistral-7B."""
    if label_str == 'Narcolepsy':
        dx_context = (
            f"The diagnosis of Type 1 Narcolepsy is supported by: "
            f"(1) critically short REM latency of {rem_lat} minutes (normal >70 min), "
            f"(2) {soremp_cnt} sleep-onset REM periods (SOREMPs) confirming hypocretin deficiency, "
            f"(3) elevated REM% of {rem_pct}% indicating REM pressure, "
            f"(4) Hodge-derived SOREMP edge weight of {soremp_edge:.4f} confirming direct W/N1→REM transitions."
        )
    else:
        dx_context = (
            f"The diagnosis of Normal Sleep is supported by: "
            f"(1) normal REM latency of {rem_lat} minutes, "
            f"(2) low SOREMP count of {soremp_cnt} (below diagnostic threshold of 2), "
            f"(3) normal REM% of {rem_pct}% within expected range, "
            f"(4) SOREMP edge weight of {soremp_edge:.4f} indicating no abnormal W→REM transitions."
        )

    return (
        f"[INST] You are a board-certified sleep medicine physician writing a clinical PSG report. "
        f"Based on the following findings, write a detailed 3-sentence clinical interpretation "
        f"using proper medical terminology.\n\n"
        f"PSG Summary:\n"
        f"- REM latency: {rem_lat} min\n"
        f"- SOREMP count: {soremp_cnt}\n"
        f"- WASO: {waso} epochs\n"
        f"- REM%: {rem_pct}%, N1%: {n1_pct}%\n"
        f"- EEG delta power: {delta:.2f} uV2\n"
        f"- GCN diagnosis: {label_str} (confidence: {confidence})\n\n"
        f"{dx_context}\n\n"
        f"Clinical interpretation: [/INST]"
    )


# ── Generate ──────────────────────────────────────────────────────────────────

def generate(tokenizer, model, prompt, max_new_tokens=100, max_sentences=2):
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    new_tokens = out[0][inputs['input_ids'].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return clean_text(raw, max_sentences=max_sentences)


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

    feat_df = pd.read_csv(args.features)
    eeg_df  = pd.read_csv(args.eeg)

    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)

    feat_df['soremp_edge'] = feat_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs
         if not sid.startswith('syn_')})

    case_studies = [
        ('narco1', 1, 0.95),
        ('n1',     0, 0.89),
    ]

    results = []

    # ── LLaMA-3-8B ───────────────────────────────────────────────────────────
    print("\nLoading LLaMA-3-8B (4-bit)...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    llama_tok   = AutoTokenizer.from_pretrained(args.llama_path)
    llama_model = AutoModelForCausalLM.from_pretrained(
        args.llama_path, quantization_config=bnb, device_map='auto')
    print("  Ready.")

    for sid, label, conf in case_studies:
        r        = feat_df[feat_df['subject_id']==sid].iloc[0].to_dict()
        eeg_r    = eeg_df[eeg_df['subject_id']==sid].iloc[0].to_dict() \
                   if sid in eeg_df['subject_id'].values else {}
        rem_lat  = round(r.get('rem_latency',0)*0.5, 1)
        soremp   = int(r.get('soremp_count',0))
        waso     = int(r.get('waso',0))
        rem_pct  = round(r.get('rem_pct',0),1)
        n1_pct   = round(r.get('n1_pct',0),1)
        delta    = eeg_r.get('eeg_delta_mean', 0)
        se       = r.get('soremp_edge', 0)
        lbl      = 'Narcolepsy' if label==1 else 'Normal'

        print(f"\n── {sid} ({lbl}) ──")
        print(f"  REM latency={rem_lat}min, SOREMP={soremp}, WASO={waso}, REM%={rem_pct}%, SOREMP_edge={se:.4f}")

        prompt = build_llama_prompt(rem_lat, soremp, waso, rem_pct, lbl)
        print("  [LLaMA-3-8B] Generating...")
        exp = "This patient " + generate(llama_tok, llama_model, prompt,
                                         max_new_tokens=80, max_sentences=2)
        print(f"  → {exp}")
        results.append({'Subject':sid,'Label':lbl,'Model':'LLaMA-3-8B',
                        'REM_latency':rem_lat,'SOREMP':soremp,'WASO':waso,
                        'REM_pct':rem_pct,'SOREMP_edge':round(se,4),
                        'Explanation':exp})

    del llama_model
    torch.cuda.empty_cache()
    print("\nLLaMA freed.")

    # ── BioMistral-7B ─────────────────────────────────────────────────────────
    print("\nLoading BioMistral-7B...")
    bio_tok   = AutoTokenizer.from_pretrained('BioMistral/BioMistral-7B')
    bio_model = AutoModelForCausalLM.from_pretrained(
        'BioMistral/BioMistral-7B', dtype=torch.float16, device_map='auto')
    print("  Ready.")

    for sid, label, conf in case_studies:
        r        = feat_df[feat_df['subject_id']==sid].iloc[0].to_dict()
        eeg_r    = eeg_df[eeg_df['subject_id']==sid].iloc[0].to_dict() \
                   if sid in eeg_df['subject_id'].values else {}
        rem_lat  = round(r.get('rem_latency',0)*0.5, 1)
        soremp   = int(r.get('soremp_count',0))
        waso     = int(r.get('waso',0))
        rem_pct  = round(r.get('rem_pct',0),1)
        n1_pct   = round(r.get('n1_pct',0),1)
        delta    = eeg_r.get('eeg_delta_mean', 0)
        se       = r.get('soremp_edge', 0)
        lbl      = 'Narcolepsy' if label==1 else 'Normal'

        prompt = build_biomistral_prompt(rem_lat, soremp, waso, rem_pct,
                                         n1_pct, delta, se, lbl, conf)
        print(f"\n  [BioMistral] Generating for {sid}...")
        exp = generate(bio_tok, bio_model, prompt,
                      max_new_tokens=150, max_sentences=3)
        print(f"  → {exp}")
        results.append({'Subject':sid,'Label':lbl,'Model':'BioMistral-7B',
                        'REM_latency':rem_lat,'SOREMP':soremp,'WASO':waso,
                        'REM_pct':rem_pct,'SOREMP_edge':round(se,4),
                        'Explanation':exp})

    # ── Save ──────────────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output,'llm_explanations.csv'), index=False)

    print("\n── Final Comparison ─────────────────────────────────────────")
    for _, row in df.iterrows():
        print(f"\nSubject: {row['Subject']} ({row['Label']}) | {row['Model']}")
        print(f"  Features: REM={row['REM_latency']}min, SOREMP={row['SOREMP']}, "
              f"WASO={row['WASO']}, REM%={row['REM_pct']}%, SOREMP_edge={row['SOREMP_edge']}")
        print(f"  Explanation: {row['Explanation']}")

    print(f"\nSaved → {args.output}/llm_explanations.csv")


if __name__ == '__main__':
    main()
