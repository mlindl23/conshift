# ConShift: Contextual Shift Modeling for Multi-turn LLM Failure Prediction

ConShift predicts whether an LLM will fail to follow instructions on the current turn **before generating its response**. Rather than treating each turn independently, it models contextual shifts in internal representations, predicted risk, and user instructions across multi-turn interactions.

It combines a frozen current-turn predictor with a lightweight recurrent module that learns a history-dependent residual correction to the failure prediction.

The target model is Qwen3-4B-Instruct-2507, with pre-generation hidden states and MiniLM instruction embeddings used as input features.

## Task and dataset

- **Task:** predict current-turn instruction-following failure before response generation.
- **Dataset:** EvolIF multi-turn conversations with evolving instructions, including format, length, required/forbidden phrases, style, and tone.
- **Dataset adaptation** preserves the original queries and turn order. Conversations are replayed with Qwen to collect responses, pre-generation hidden states, and turn-level failure labels.
- **Labels:** failure if any active instruction is violated, and success if all pass. Use official checkers for deterministic constraints and a local Qwen judge for subjective constraints.
- **Filtering:** exclude generation failures, truncated responses, unresolved labels, and examples missing required hidden states.

## Method

ConShift extends a frozen current-turn predictor with a lightweight GRU-based temporal module to capture contextual shifts across multi-turn interactions.

1. **Current-turn prediction:** Predict failure risk from the current hidden state using a frozen linear head.
2. **Contextual shifts:** Extract hidden-state differences, risk changes, and instruction-level shifts from preceding turns.
3. **Temporal modeling:** Encode historical features using a GRU.
4. **Residual correction:** Refine the current-turn prediction through a learned history-dependent correction without modifying the original predictor.

## Results

Historical results on an in-distribution (ID) benchmark of 969 turns. AP means average precision. Higher AP/AUROC and lower Brier are better.

| Model | AP (%) | AUROC (%) | Brier |
|:---:|:---:|:---:|:---:|
| Constant prior | 78.74 | 50.00 | 0.1677 |
| Single-step temporal baseline | 88.98 | 70.65 | 0.1579 |
| Original probe | 91.70 | 76.03 | 0.1417 |
| **ConShift** | **94.83** | **83.47** | **0.1253** |

Constant prior predicts the training failure rate for every input. Original probe uses only the current hidden state. Single-step temporal baseline combines the current hidden state with its difference from the previous turn.

| Component removal | AP (%) | AUROC (%) | Brier |
|:---:|:---:|:---:|:---:|
| Full model | 94.83 | 83.47 | 0.1253 |
| Without historical correction | 92.22 | 77.32 | 0.1387 |
| Without instruction shift | 92.81 | 78.77 | 0.1442 |
| Without learned projection | 93.07 | 79.49 | 0.1397 |

ConShift achieves the best reported performance across all three metrics. Removing historical correction or instruction features reduces performance, suggesting that both contribute to failure prediction.
