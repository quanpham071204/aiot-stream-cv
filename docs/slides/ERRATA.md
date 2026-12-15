# Corrections for the presentation

**Present `dot_v5.pptx`** (v3 reworded and checked by a second reviewer). `cv_slides_v3.pptx` is built by `make_slides.py`, follows the order of the report chapter and uses its
final numbers. The notes below concern the older `cv_slides_v2.pptx` and the recorded videos.

In `cv_slides_v2.pptx`, slides 4, 6, 7, 8, 9, 11, 13 and 14 were updated. The remaining slides and recorded videos retain their original content.

- For foam results (step 3), distinguish 41 visual estimates from seven manually drawn masks. Report 5.6 points on the combined full-rate evaluation and 5.0 on masks alone. Clip IDs in the historical foam overlay start at 1 for g05.
- For water colour (step 4), the black-border example illustrates earlier behaviour. The current pipeline excludes the invalid warp region. A wall patch was used in simulation. A real grey card has yet to be evaluated.
- For overflow (step 5), the three-reading count holds in the middle band. The demo can also confirm after two or more consecutive high readings spanning at least 0.25 s. The 2 fps alarm times on clips 1 and 3 are 4.38 s and 5.38 s. A person or shadow can trigger the same rule.
- Use the [measurement notes](../verification.md) when presenting historical figures. The evaluation set influenced earlier choices. Independent field validation remains outstanding.
