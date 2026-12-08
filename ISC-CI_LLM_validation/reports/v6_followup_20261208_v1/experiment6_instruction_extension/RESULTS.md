# Three local model families

| model                    | split       |   items |   positives |   threshold |   sensitivity |   specificity |   precision |   recall |    d_prime |    auroc |   average_precision |   forward_fraction |   tp |   fp |   tn |   fn |
|:-------------------------|:------------|--------:|------------:|------------:|--------------:|--------------:|------------:|---------:|-----------:|---------:|--------------------:|-------------------:|-----:|-----:|-----:|-----:|
| deberta_nli              | development |    1070 |         538 | 0.000456922 |      0.951673 |     0.0958647 |    0.515609 | 0.951673 |  0.351966  | 0.610497 |            0.639942 |           0.928037 |  512 |  481 |   51 |   26 |
| deberta_nli              | test        |    1100 |         536 | 0.000456922 |      0.945896 |     0.113475  |    0.503476 | 0.945896 |  0.394078  | 0.63331  |            0.628665 |           0.915455 |  507 |  500 |   64 |   29 |
| flan_t5_small            | development |    1070 |         538 | 0.399242    |      0.951673 |     0.056391  |    0.504931 | 0.951673 |  0.0744845 | 0.566883 |            0.568869 |           0.947664 |  512 |  502 |   30 |   26 |
| flan_t5_small            | test        |    1100 |         536 | 0.399242    |      0.921642 |     0.0638298 |    0.483366 | 0.921642 | -0.106393  | 0.58467  |            0.585514 |           0.929091 |  494 |  528 |   36 |   42 |
| qwen2_5_0_5b_instruction | development |    1070 |         538 | 0.157338    |      0.951673 |     0.180451  |    0.540084 | 0.951673 |  0.741635  | 0.660648 |            0.652826 |           0.885981 |  512 |  436 |   96 |   26 |
| qwen2_5_0_5b_instruction | test        |    1100 |         536 | 0.157338    |      0.942164 |     0.150709  |    0.513211 | 0.942164 |  0.535372  | 0.704107 |            0.715183 |           0.894545 |  505 |  479 |   85 |   31 |

Same frozen4000 cells, object-and-feature-disjoint partitions, thresholds selected on development only. Instruction model uses chat-formatted atomic applicability and normalized True/False next-token logits, not calibrated probability of ground truth. Uncertain Luna cells are preserved separately and never used to tune binary thresholds. No paid inference, feature-matrix edits, or cognitive training.
