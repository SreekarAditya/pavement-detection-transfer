# The pilot audit was not run

Decision of the authors, 8 December 2026, before any audit image was labeled.

The procedure and drawing order in this folder were fixed in commit accfc15. Two of the authors labeled only the 10 practice images, which the audit could never reach. On those images their boxes agreed one-to-one at intersection over union 0.5 for 19 of 64 and 53 boxes. Most of the disagreement came from how each person split or merged cracks into boxes, not from cracks one saw and the other did not.

Two labelers cannot characterize how much labels vary between people, and that variability is already documented for pavement distress surveys with many trained raters (Federal Highway Administration, Study of LTPP Distress Data Variability, FHWA-RD-99-074, 1999). The pilot audit (amendment, Section 7) and the quantities that depended on it (labeling time, amendment Section 4 item 3; the measured error rate q, item 5) are therefore replaced as follows:

- auditor-error sensitivity over a range of error rates, with the frozen `noise_sensitivity.py` unchanged, instead of one rate measured on two people;
- label cost reported as the share of the network's images labeled, without hours;
- the worked decision record produced from one audit on fully labeled data.

The deviation is reported in the paper. No audit image was labeled; the practice labels are not used in any result.
