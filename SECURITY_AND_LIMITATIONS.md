# Security, Data Leakage Scope & Limitations

## Security Controls
- **No Arbitrary Code Execution**: Neither browser imports nor Python backend endpoints execute uploaded scripts (`eval` / `exec` prohibited).
- **Input & Size Validation**: Browser dataset imports enforce a 25 MB limit (`MAX_IMPORT_BYTES`), strict JSON/JSONL/CSV parsing, and HTML escaping in reports/UI.
- **External Model Endpoints**: Restricted to explicit user-configured `http://` or `https://` URLs with an 8-second `AbortController` timeout and schema validation. No hardcoded API secrets.
- **Rate Limiting & CORS**: Backend API (`backend/app/security/validation.py`) implements sliding-window rate limiting and restricted localhost origins.

## Methodological & Leakage Limitations
1. **Leakage Audit Scope**: Automated checks detect exact cross-split duplicates, group overlap, identifier/target leakage patterns, temporal ordering violations, sampled near-duplicates (`200x200` in browser), global z-score preprocessing signatures, and test-set reuse counts. It cannot detect semantic paraphrases beyond Jaccard token overlap or upstream pretraining contamination.
2. **Browser Multimodal Execution**: Browser mode does not execute large vision-language neural networks on raw pixels; it evaluates precomputed descriptors or imported predictions (e.g. VHELM JSONL).
3. **Robustness Scope**: Stress tests measure resistance to modeled feature corruptions, not worst-case certified adversarial bounds.
4. **Statistical CIs**: Per-group Wilson CIs assume i.i.d. samples within each group; clustered correlations require hierarchical resampling.
