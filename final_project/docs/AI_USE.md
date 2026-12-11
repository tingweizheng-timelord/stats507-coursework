# Use of generative AI

The course asks students to follow the University of Michigan guidance on generative AI
(https://genai.umich.edu/resources/students). This file records how AI was used in the project. The
report summarizes it in Section II-B and in its Acknowledgment.

* **Reference labels.** Claude Opus 5.5 (Anthropic) assigned the six labels for the 300 sampled
  reviews and the repeat labels for 30 of them, as described in Section II-B of the report and in
  `docs/LABELING_PROTOCOL.md`.
* **Code.** Claude helped write and debug the Python modules, the unit tests, the figure code and the
  LaTeX source. Every result quoted in the report is computed by the scripts in `src/` and written
  to `report/values.tex` and `report/tab_*.tex`; fixed design constants such as thresholds and window
  sizes are set in `src/config.py`.
* **Writing.** Claude helped revise the report.
