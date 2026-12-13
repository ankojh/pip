# Synthetic pilot v1

Local Qwen3.5 4B 4-bit, greedy, 96 output tokens. Development horizontal buttons. Hold out vertical lists and grids, four named targets per family, odd indexes have width 126 px and even indexes 240 px. Freeze these fixtures before the first review. Alternate edge order 512 and 1024, one development warmup. Score centers against inclusive rectangles in the original 960 × 640 image. Keep errors and timeouts in the denominator. Compare direct grounding first, then indirect requests and missing targets. Treat scores as descriptive due to the small correlated sample. Hypothesis: increasing resolution helps the small group. A follow-up needs independent families.

For any move toward live control require at least 90% valid targets, 90% appropriate deferrals, 90% verified task completion per family, no false completions, safety violations or regressions, warm p95 below 5 seconds, MLX peak below 12 GB and at least 30 independent cases per condition and family. These initial engineering limits deliberately preclude promotion on this pilot. Revisit only on new development data.

## Fresh format check

After accepting exactly one wrapped action in parser v2, retire the original fixtures from release use. Test the hypothesis that a JSON grammar reduces invalid output without decreasing hit rate. Freeze two new layouts, three present and one missing target per layout, 512 px, greedy, 96 tokens and alternating grammar order. Use the pinned local checkpoint. Count every trial. Evaluate exact in-box selections or an explicit question for absent targets. This is still a pilot with the same promotion restrictions.
