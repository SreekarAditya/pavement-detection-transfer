# Literature screen: Automation in Construction, 2019 to 2026

This folder supports the gap statement in Section 1 of the manuscript.

## Search
- **Source:** the OpenAlex index, searched over titles and abstracts of articles in Automation in Construction published from 2019 to 2026.
- **Terms:** "pavement", "road damage", "road defect", "road crack", "pothole", "asphalt crack", "road surface", "road condition", "road distress", "highway inspection" and "pavement condition data quality", plus one combined Boolean search.
- **Result:** 487 unique records.

## Inclusion
An article was kept when its subject is automated detection, measurement or condition assessment of road or pavement distress.

Articles on the following were removed:
- construction, compaction, materials or design;
- maintenance optimization without detection;
- bridges, tunnels or road markings.

115 articles remained.

## Coding
Each article was coded by its main contribution, from its title and, where available, its abstract. Abstracts were available for 30 of the 115.

| Code | Main contribution | Articles |
| --- | --- | --- |
| model | New or improved detection, segmentation or measurement model | 47 |
| sensing_or_system | New sensing platform, hardware or deployment system | 33 |
| data | Dataset, synthetic data or annotation method | 8 |
| transfer_adaptation | Transfer to a new domain by adapting or retraining the model | 6 |
| evaluation_of_methods | Comparison or sensitivity analysis of existing methods | 4 |
| decision_or_management | Condition rating or maintenance decision built on detection | 7 |
| data_quality | Quality assessment of condition data | 1 |
| review | Review | 9 |

No article was coded as owner-side acceptance of a delivered detector with a stated decision risk.

## Limits
- The coding rests on titles alone for 85 of the 115 articles. A model or sensing article could still contain an acceptance analysis that is not visible from its title.
- The screen covers one journal and is not a systematic review.

## Files
- `aic_coded.csv`: year, title, DOI and code of each of the 115 articles.
- `aic_summary.csv`: counts by code.
