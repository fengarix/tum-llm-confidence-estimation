# radialog-conf-est - MLMI Practical Course SS24

This is a repository to calculate confidence estimation on LLM

## Implemented Algorithm:

Currently, there are 5 implemented algorithms:
- Kuhn, 2023 https://arxiv.org/pdf/2302.09664
- Duan, 2023 with original sentence transformers https://arxiv.org/pdf/2307.01379
- Duan, 2023 with medical related sentence transformers (pritamdeka/S-PubMedBert-MS-MARCO) https://arxiv.org/pdf/2307.01379
- Kadavath, 2022 simple entropy https://arxiv.org/pdf/2207.05221
- Simple logit (summation of token probability)

## Usage
copy folder to your script
```python
from confidence_estimation.confidence_estimation import ConfidenceEstimation

ce = ConfidenceEstimation()
ce_result = {}
ce_result['kuhn_2023'] = ce.calculate_kuhn_2023(prompt, sentences, logits_sentences)
ce_result['duan_2023_med'] = ce.calculate_duan_2023(prompt, sentences, logits_sentences, token_sentences, st="med")
ce_result['duan_2023_ori'] = ce.calculate_duan_2023(prompt, sentences, logits_sentences, token_sentences, st="ori")
ce_result['simple_entropy'] = ce.calculate_simple_entropy(logits_sentences)
ce_result['simple_logit'] = ce.calculate_simple_logit(logits_sentences[0])
```

or see `../notebooks/conf_est-usage.ipynb` for example usage
