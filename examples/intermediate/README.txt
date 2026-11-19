Components in the trace (letters used in the file names)
A  Input validator     - reads the input file, normalises text, checks required fields
B  Example retriever   - TF-IDF search over the training pool (strategies C and D)
C  Prompt builder      - builds the chat messages for each strategy
D  DeepSeek API adapter- sends the request, measures time, retries transport errors
E  Response validator  - JSON parse + schema check, assigns a status and label
F  Output exporter     - writes the final recommendation and the review CSV

module_A_to_B.json  validated issue record (no label) passed to retriever / prompt builder
module_B_to_C.json  examples selected for every strategy, with similarity scores
module_C_to_D.json  request sent to the API for every strategy (model, parameters, messages)
module_D_to_E.json  what the API returned (raw content, finish reason, usage, latency, attempts)
module_E_to_F.json  validation result per strategy (status, label, detail)
