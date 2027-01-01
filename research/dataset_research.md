# Dataset research

Use MultiNLI for supervised NLI and FEVER for a separate factual verification evaluation. FEVER evidence sets may require multiple sentences. Do not label arbitrary retrieved passages with the claim verdict. NOT ENOUGH INFO examples require special handling because no gold evidence is supplied. Use BEIR qrels for binary relevance and retain original query and document identifiers. Partial relevance is not available from binary qrels.

Check upstream dataset terms and individual corpus licenses before redistribution. Preserve attribution and split names. Keep test splits untouched during tuning. Group related claims when creating new splits and remove exact duplicates across splits. Source quality and temporal labels require a documented human annotation process; no synthetic labels are treated as ground truth.
