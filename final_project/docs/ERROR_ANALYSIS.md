# Error analysis of the frozen BART classifier on the held-out test reviews

Source: `results/test_errors.csv`, which lists every false positive and false negative by review ID
and aspect for both frozen classifiers, and the BART scores in `results/bart_annotation_w0.csv`. The
cases below were read in full and are paraphrased, so no review text is redistributed. They
illustrate mechanisms and are not a random sample, so they do not estimate how common each
mechanism is.

| Review ID | Aspect | Error | BART score | What happened, paraphrased | Mechanism |
|---:|---|---|---:|---|---|
| 643437220 | crowd | FP | 1.00 | Short review praising the rides but calling the lines far too long | Queue complaint read as crowding |
| 592153909 | crowd | FP | 0.92 | Regrets paying a high price to queue an hour for each ride | Queue and cost complaint read as crowding |
| 247975282 | staff | FP | 0.97 | Day spoiled by queues for rides, food and toilets, with no employee criticized | General negativity spills into staff |
| 126555311 | staff | FP | 0.80 | Park packed by late morning, blamed on annual pass holders | Crowding complaint spills into staff |
| 507257466 | staff | FP | 0.84 | Very crowded, waits of one to two hours, only two rides | Crowding and waiting spill into staff |
| 444647524 | wait | FN | 0.05 | Ten hours in the park but only five or six rides | Implicit waiting complaint |
| 594719867 | wait | FN | 0.12 | Recommends the park to anyone who enjoys queuing for hours | Sarcasm |
| 215181822 | wait, food | FN | 0.32, 0.04 | Long review mentioning line cutting and food smells while queuing | Indirect complaints late in a long review |
| 321489854 | food | FN | 0.08 | Admits the food can be mediocre and overpriced before praising the park | Concessive framing |
| 471986044 | food | FN | 0.05 | Complains about too few places to eat | Availability not linked to food |
| 662641193 | closure | FN | 0.18 | Main attractions shut although the full fee was paid | Price framing hides the closure |
| 126795450 | closure | FN | 0.01 | Very positive review whose only disappointment was a broken ride | Single negative inside strong praise |
| 326544395 | closure | FN | 0.49 | Two rides not working, accepted as necessary maintenance | Score just below the threshold |

## Mechanisms

1. **Cross-aspect errors, the main source of false positives.** Strongly negative reviews about queues or
   crowds receive high scores for unrelated hypotheses, especially staff and crowding.
2. **Queues read as crowds.** For the NLI model, long lines entail too many people, while the
   guideline treats them as separate aspects.
3. **Implicit, sarcastic or concessive complaints, the main source of false negatives.**
4. **Late or isolated complaints inside otherwise positive reviews.**

The keyword rule fails in a different way. It flags any mention of an aspect, so neutral or positive
mentions in 4 and 5 star reviews become false positives, mostly for food, waiting and crowding. This
is why its precision falls sharply once test metrics are weighted to the review population.
