# Original Object Scope: Automation Audit

Date: 2026-11-23. Read-only source audit before changing the hosted collection.

## Finding

The 26 manual-review flags are not missing original Stage 1 identities. They
originate from the stricter one-to-one crosswalk to the 293-object ISC-CI domain.
The original Stage 1 metadata contain 350 unique names, 350 stable IDs and category
labels for every row. V3/V3.1 feature generation needs that original domain, not
the downstream crosswalk. The prior gate unnecessarily coupled generation to
transfer metadata and can be removed without dropping or merging original IDs.

Evidence: `configs/stage1_collection/objects_template.csv` preserves original
indices/names/categories/size separately from `legacy_current_object` and
`identity_reviewed`. The 26 rows are grashopper, axe2, spanner, crowbar2, oil_can,
furnace, coffee_maker, butterknife, jar, bass(guitar), contrabass, flute2, panpipe,
jogging, costume, hat2, sweater2, axe, bowl, machinegun, rope, doublegun,
delivery_van, motorbike2, moped and truck2. Many are ordinary original names
whose spelling/translation did not match the later dataset; that does not make
them unusable Stage 1 stimuli.

The original source is pinned ISC revision
`4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`, `data/leuven_size.csv` and
`data/leuven_rum_nozeroes.ex`; source hashes are in the collection source manifest.
Existing `stage1_collection.load_objects` checks full source metadata but also
retains crosswalk-review flags. Hosted v1 `plan` and `execute` turned those flags
into generation prerequisites. New automation must not use them as prerequisites.

## Identity Versus Interpretation

Removing the crosswalk gate does not prove every original English name is
unambiguous. Numeric suffixes, parentheses, synonyms and translation anomalies
still need explicit handling. Automated resolution should consume only original
name/category metadata, never human feature values or behavioral outcomes.

Every output keeps the original ID, row index and name. Any inferred meaning,
alternative label, confidence and source evidence are additional fields, not
replacement identities. Unusual source labels remain visible in the rendered
stimulus; category/interpretation clarifications are separately flagged. Uncertain
or invalid resolution falls back to the source name plus category, with uncertainty
retained. It does not trigger a request for human approval.

There is no justified automatic 350-to-293 transfer merely because generation
works. A downstream operation that needs that mapping must explicitly declare
and audit it; the new Stage 1 collection and training use the original 350 rows.

## Budget State Before Amendment

The existing ledger has cap $25, 40 job records, $0.004283 conservatively settled,
and zero unsettled reservations. Ordered full job-row SHA-256:
`30cb9249b9f547fb06548435e1f7aeb2324a0ac4d74d037bc4910b702f4d8c02`.

The authorized $50 is a new total, not $50 additional. Amendment must preserve
every existing job/request/response/charge, update cap metadata in-place inside
a transaction, and append authorization and before/after evidence. It must not
delete, replace or reinitialize the ledger. No paid production calls are part
of this audit or the implementation/offline verification phase.
