# Data Cleaning Report

## Steps Taken

1. **Dataset Ingestion**:
   - Downloaded `heegyu/esconv-KEMI` (ESConv) from HuggingFace.
   - Downloaded `nbertagnolli/counsel-chat` (CounselChat) from HuggingFace.
2. **Formatting**:
   - For `ESConv`, grouped dialog array lists and extracted `usr` and `sys` sequential turns as `instruction` and `response` pairs.
   - For `CounselChat`, mapped the user's `questionText` to `instruction` and the counselor's `answerText` to `response`.
3. **Safety Filtering**:
   - Applied a rule-based safety filter module (`safety_filter.py`).
   - Removed any conversation pairs containing:
     - Suicide ideation, self-harm intent, extreme hopelessness, or immediate danger language.
     - Toxic, dismissive, or harmful responses from the AI/supporter side.
4. **Final Export**:
   - Exported the resulting dictionary to `cleaned_dataset.json` in the specified format.

## Statistics

- **Initial Combined Size**: 12803
- **Removed (Unsafe/Toxic)**: 192
- **Final Dataset Size**: 12611
