# Novel Prediction Record Assembly Repair

Date: December 11, 2026. Revision: novel_records_v1.

After the bounded-memory continuation, every remaining statistical stage and the
conditional-extension gate completed. Process peak memory was about1.92GB; the
earlier9.95GBviolation remains in the historical resource record. No models were
retrained. The next error was metadata assembly, not model inference: the frozen
stimulus bank already contains a candidate field, and dict(**record,candidate=...)
provided that same keyword twice.

The correction updates a copied mapping rather than unpacking duplicate keywords.
It first checks that an existing candidate ID agrees with the frozen row order;
an ID mismatch is an error, never a silent relabelling. Original stimulus records
are not mutated. Predicted margins, stimuli, model states, gates and analysis
settings are unchanged. All predictions saved before the failure are hash-checked.

TDD RED: missing novel_result_record import. Regression tests verify existing IDs,
unchanged input dictionaries and rejection of mismatched IDs. The original active
registry,23source snapshots,6,893completed-artifact hashes and14existing report
hashes were preserved before this one-file implementation change. A separate
versioned registry retains that history and the new tests. Completion/publication
remain gated; this repair introduces no new experiment or fit.
