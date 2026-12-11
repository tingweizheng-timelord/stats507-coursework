# Complaint annotation guideline

**Unit.** One review. Read the whole review and assign six independent binary labels. Label an
aspect `1` only when the writer expresses dissatisfaction with it, explicitly or by clear
implication. Label it `0` when the aspect is absent, mentioned neutrally or praised. A review may
have several positive labels. Mixed sentiment counts, so praise elsewhere does not cancel a
criticism of this aspect. Judge from the text only, never from the park, date, star rating,
reviewer location or any model output.

| Aspect | Label 1, complaint | Label 0, no complaint |
|---|---|---|
| `wait` | Long or frustrating queues, excessive waiting, inefficient queue handling, including FastPass failures and queue jumping | Short or acceptable waits, neutral timings, generic advice such as arriving early |
| `price` | Expensive tickets, food, merchandise or parking, poor value for money, unfair fees | Neutral or reasonable prices, explicit value praise such as expensive but worth it |
| `food` | Poor taste or quality, limited choice such as few vegetarian options, closed eateries, a bad dining experience | Price of food alone, neutral mention, praise |
| `staff` | Rude, unhelpful, inattentive or misinforming employees, too few employees, poor guest services | Friendly staff, general complaints with no link to employees |
| `crowd` | Unpleasant overcrowding, congestion, too many people, a packed park | Neutral popularity, an ordinary busy atmosphere, advice to visit on weekdays |
| `closure` | Attractions or shows closed, broken, under refurbishment or cancelled and reported as a loss | Closures noted neutrally or explicitly without impact, ordinary opening hours |

## Conventions for recurring borderline cases

These were fixed before any model output was viewed.

1. **Queues for restaurants.** `wait = 1`. Set `food = 1` only if the food, the choice or the dining
   experience itself is criticized.
2. **Queue jumping by other guests** described negatively. `wait = 1`.
3. **Expensive stated as a drawback.** `price = 1`. Expensive but worth every penny, or pricey as
   expected for any theme park, gives `price = 0`.
4. **Warnings drawn from the visit**, such as expecting waits of 80 to 100 minutes, count. Generic
   tips such as going on a weekday do not.
5. **Closed restaurants.** `food = 1`, because they concern dining, not attractions or shows.
6. **Ride breakdowns while waiting.** `closure = 1` and usually `wait = 1`.
7. **Cancelled fireworks or parades** reported as a disappointment. `closure = 1`.
8. **Understaffing**, such as too few staff at the food stands. `staff = 1`.

## Invented examples, not dataset text

* Lines were long, but the rides were great. `wait = 1`
* No long queues, excellent service, affordable food. All labels `0`
* The meals were overpriced and tasted awful. `price = 1`, `food = 1`
* Too many guests and two main rides were broken. `crowd = 1`, `closure = 1`
* A large crowd, but we enjoyed the atmosphere. `crowd = 0`

## Sampling design

The 300 distinct reviews are frozen in `data/annotation_manifest.csv` with seed 507. They come from
nine strata formed by park and rating group, with groups of 1 or 2, 3, and 4 or 5 stars. There are
100 development reviews, about 11 per stratum, and 200 test reviews, about 22 per stratum. Column
`N_h` is the stratum size in the eligible corpus and `n_h` the number sampled in that split, so
`N_h / n_h` is the inverse probability weight. Column `repeat` marks the 30 reviews reserved for
repeat labelling. `annotation_blind_ids.csv` gives the same IDs in shuffled order without strata.
