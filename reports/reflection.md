# 1-Page Reflection

## What Worked
The data preparation pipeline was highly successful. By merging the `heegyu/esconv-KEMI` dataset (to provide multi-turn empathetic dialogues) with `nbertagnolli/counsel-chat` (to provide longer-form, grounded therapist advice), the model had a strong foundation for handling emotional conversations. Additionally, employing QLoRA (4-bit quantization with PEFT adapters) allowed us to train a large 8-billion parameter model extremely efficiently, coming in at an estimated cost of just $0.36 for over 12,000 samples.

## What Failed or Needed Adjustments
During the initial data preparation, I encountered an issue where the original `EmpatheticDialogues` dataset script was deprecated for security reasons by Hugging Face's dataset builder. I had to pivot and parse the pre-processed `ESConv` dataset instead to substitute the conversational pairs. 

Furthermore, I encountered `protobuf` and memory allocation issues when attempting to run the Llama-3-8B initialization on a local Windows machine. I realized the model weights required over 5GB of active memory just to quantize, overflowing the system's paging file. 

## Future Improvements
Relying strictly on a regex/rule-based safety filter (as I did in `safety_filter.py`) is fast and requires zero compute, but it is rigid. It successfully caught 192 toxic/suicidal examples in our training data and achieved 100% precision on our test prompts, however, it could be easily bypassed by paraphrased prompts. 

In the future, I would improve the safety layer by implementing a lightweight specialized safety classifier (like LlamaGuard) to check prompts and responses asynchronously, offering much better semantic understanding of "hopelessness" and "danger" than raw keyword triggers. Additionally, I would explore Direct Preference Optimization (DPO) to align the model further towards harmlessness without needing an external intercept module.
