# StealthMatrix — Adversarial Evaluation of Network Intrusion Detection Systems

**Author:** Usama Mustafa
**Domain:** Network security · Adversarial ML · Explainable AI
**Stack:** Python · TensorFlow · GANs · scikit-learn · SHAP / LIME

An end-to-end pipeline that uses generative adversarial networks to synthesise adversarial network attack packets, then evaluates the robustness of deep-learning and classical NIDS models under those perturbations.

---

## Why

NIDS papers report high accuracy on benchmark traffic. They almost never report whether those models survive an attacker who actively *crafts* traffic to evade them. This project closes that gap with a reproducible adversarial evaluation pipeline.

## Pipeline

1. **GAN-based packet generator** — synthesises benign-shaped adversarial flows that preserve protocol structure
2. **DLNID** — CNN+LSTM deep-learning NIDS trained on NSL-KDD
3. **LS-SVM (Fast)** — classical baseline for direct comparison
4. **Comparator** — head-to-head ROC / F1 / detection-rate curves
5. **Evaluator** — SHAP and LIME explanations on both models, before and after adversarial perturbation

## Findings (NSL-KDD)

- DLNID and LS-SVM both achieve high baseline detection rates
- Both degrade measurably under GAN-crafted adversarial flows
- SHAP / LIME analysis localises *which* features the attacker exploits to evade detection — not random features, but the same handful across attack runs
- Adversarial robustness is not correlated with clean accuracy

## Run

```bash
pip install -r requirements.txt
python check_dependencies.py
python generator.py            # produce GAN-synthesised packets
python DLNID.py                # train + evaluate deep NIDS
python LsSVM_Fast.py           # train + evaluate LS-SVM baseline
python compare_nids.py         # head-to-head comparison
python evaluator.py            # SHAP / LIME explanations
```

Or run the full pipeline:

```bash
python main.py
```

## Datasets

NSL-KDD (`KDDTrain+.csv`, `KDDTest+.csv`) shipped for reproducibility. The generator can be retargeted at any tabular flow dataset — see `generator.py`.

## Layout

- `generator.py` — GAN packet synthesiser (encoder/decoder kept consistent across the pipeline)
- `DLNID.py` — CNN+LSTM NIDS
- `LsSVM_Fast.py` — fast LS-SVM baseline
- `compare_nids.py` — comparison plots/tables
- `evaluator.py` — SHAP/LIME analysis with adversarial robustness metrics
- `stealth-extended/` — extended pipeline including main NIDS pipeline orchestrator

## License

MIT
