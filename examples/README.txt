Representative artefacts of one complete execution (run.bat on examples\input\sample_issue.json).
run.bat writes a full trace to outputs\run_<timestamp>\ and then copies it here, so these files
always come from the latest real run. See REPRODUCIBILITY.md section 4 for a step-by-step guide.

input\          the input issue (no reference label)
intermediate\   data passed between components: module_A_to_B.json ... module_E_to_F.json (+ README.txt)
prompts\        sample_prompt.txt = exact messages sent for strategy C; one file per strategy
llm_responses\  sample_llm_response.txt = raw model output + how it was processed; one per strategy
logs\           sample_run.log = timestamped log of the execution
output\         sample_output.json (final recommendation), sample_review.csv (for a maintainer)
