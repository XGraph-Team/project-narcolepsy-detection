\# Narcolepsy Detection Using Hodge-Decomposed Sleep Stage Transition Graphs



This repository contains the code and paper for our study on interpretable narcolepsy detection using graph-based methods applied to polysomnography (PSG) data.



\## Paper



T. Rashme, Z. Chen, H. Wang, "Interpretable Narcolepsy Detection Using Hodge-Decomposed Sleep Stage Transition Graphs," manuscript under revision, 2026.



\## Dataset



This study uses the MNC (Mayo Narcolepsy Cohort) dataset, available through the National Sleep Research Resource (NSRR).

Access must be requested directly from NSRR: https://sleepdata.org/datasets/mnc



\## Method



\- Sleep stage transition graphs constructed from PSG recordings

\- Hodge decomposition to extract gradient, curl, and harmonic flow components

\- Graph Attention Network (GAT) for narcolepsy classification

\- LLM-based interpretability layer for clinical explanation



\## Code Structure



\- data/ - Feature extraction and early pipeline scripts

\- mnc\_pipeline/ - Full multi-phase analysis pipeline (Phase 1-12)



\## Requirements



See mnc\_pipeline/requirements.txt



\## Contact



Tamanna Rashme - tyr17@msstate.edu

Advisor: Dr. Zhiqian Chen, Dr. Haifeng Wang

