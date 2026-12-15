# Slides of the CV part

- **`cv_slides.pptx`: the deck to present** (16 slides and 4 backup slides, speaker notes in English). It is the
  draft below, reworded and checked against the report chapter by a second reviewer.
- `cv_slides_draft.pptx`: built by `python docs/slides/make_slides.py` (drawing helpers in `slide_kit.py`). Its
  numbers come from `docs/report/cv_chapter.tex`. Rebuilding it does not change `cv_slides.pptx`.
- `cv_step1_stream.mp4` … `cv_step5_overflow.mp4`, `cv_dataflow_animation.mp4`, `cv_workflow_tutorial.mp4`: recorded
  explanation videos from 11–12 December. They show earlier numbers; read them with the notes below.

## Notes for the recorded videos

- For foam results (step 3), distinguish 41 visual estimates from seven manually drawn masks. Report 5.6 points on the combined full-rate evaluation and 5.0 on masks alone. Clip IDs in the historical foam overlay start at 1 for g05.
- For water colour (step 4), the black-border example illustrates earlier behaviour. The current pipeline excludes the invalid warp region. A wall patch was used in simulation. A real grey card has yet to be evaluated.
- For overflow (step 5), the three-reading count holds in the middle band. The demo can also confirm after two or more consecutive high readings spanning at least 0.25 s. The 2 fps alarm times on clips 1 and 3 are 4.38 s and 5.38 s. A person or shadow can trigger the same rule.
- Use the [measurement notes](../verification.md) when presenting historical figures. The evaluation set influenced earlier choices. Independent field validation remains outstanding.
