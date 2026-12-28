# Robot leaderboard noise

Would a robot leaderboard keep its order on a new set of tasks?

84% of the uncertainty about how two models would compare on new tasks comes from which tasks were picked. Only 16% comes from repeating them. So more tasks help far more than more trials:

| Tasks | Trials per task | Total trials per model | Smallest gap to trust |
|---|---|---|---|
| 6 | 20 | 120 | 13.8 points |
| 6 | 40 | 240 | 13.2 points |
| 6 | 200 | 1200 | 12.7 points |
| 12 | 10 | 120 | 10.5 points |
| 20 | 6 | 120 | 8.9 points |
| 30 | 4 | 120 | 7.9 points |
| 40 | 3 | 120 | 7.4 points |

**Live page:** https://nagpalkrishna5.github.io/robot-leaderboard-noise/

![The full page](page.png)

## Choosing tasks and trials

If setting up one task costs as much as `c` trials, the best number of trials per task is `sqrt(c × trial variance ÷ task variance)`, about `2 × sqrt(c)` here. The live page works out the plan for any setup cost.

## Run it

```
pip install numpy scipy
git clone https://github.com/robocurve/replicate
python3 analyse.py replicate/papers/bitter-lesson/figure-2/robodojo-milestone-mix.json
```

## Checks

- All 15 scores match the published ones, and every interval limit is within 0.9 points.
- In 4,000 simulated leaderboards with known noise, the method recovers both noise sizes on average.
- In the same simulation, an interval built only from repeat trials covers the true gap on new tasks 58% of the time, not 95%.
- With one entry per model (nine models), the task share is 87%. Leaving out one task at a time, it runs from 73% to 86%.

## Limits

Robocurve's published intervals are right for its six fixed tasks. This asks a different question, and treats those tasks as a random draw from a larger set. They were chosen, and six is few. The budget planner assumes every new task costs the same to set up.

The data is from [Robocurve's replication repo](https://github.com/robocurve/replicate), November 2026: 15 entries and 1,800 trials. The live board has more models. Robocurve's data is not copied here; `results.json` holds summary numbers worked out from it.

By Krishna. Independent work, not published by Robocurve.
