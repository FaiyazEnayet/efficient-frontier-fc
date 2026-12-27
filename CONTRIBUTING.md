# Contributing to Efficient Frontier FC

Thanks for your interest in Efficient Frontier FC. Contributions that make the valuation sharper, the optimizer stronger, or the documentation clearer are all welcome.

## Getting set up

Efficient Frontier FC targets Python 3.10 or newer. From a fresh clone:

```sh
python -m pip install -e ".[dev]"
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
```

The test suite is the same one CI runs on every pull request, so a
green local run is a good predictor of a green CI run.

## How to contribute

1. For a small fix, open a pull request directly. For a larger change,
   or anything that changes reported numbers, please open an issue
   first so the design can be agreed before code is written.
2. Fork the repository, create a branch from `main`, and keep the
   change focused on one thing.
3. Add or update tests with your change. Bug fixes need a regression
   test that fails on the old behavior and passes with the fix.
4. Update the documentation in the same pull request when behavior
   changes, including the README and `CHANGELOG.md` where they state
   the behavior you changed.
5. Make sure `python -m pytest tests -q` passes, then open the pull
   request against `main` with a clear description of what changed and
   why.

## Research standards

Efficient Frontier FC results only mean something if the evaluation stays
honest. Contributions are held to the same standard as the existing
code:

- **Constraints stay hard.** Budget, squad size, and position rules are
  feasibility constraints, not soft preferences. An infeasible squad is
  reported as infeasible, never quietly relaxed.
- **Proxies are labeled as proxies.** Wage proxies and fitted player
  values state their source and era. Models fitted on older seasons are
  not presented as if they were fitted on current squads.
- **No leakage from the future.** Player value at a decision point uses
  only matches played before that point. Anything that reads later
  results to inform an earlier pick will not be merged.
- **Numbers carry their context.** Reported squads state the budget, the
  season, and the data source behind them.
- **Explanations match the optimizer.** Squad explanations and budget
  sensitivity come from re-solving the same problem, not from a separate
  approximation that can disagree with the chosen squad.

## Data policy

Please do not include raw third-party datasets, API credentials, or
scraped data whose terms do not allow redistribution in pull requests.
Code, tests with small synthetic fixtures, aggregate results, and
documentation are all welcome. If your change needs data to demonstrate,
use a synthetic fixture with known ground truth, as the existing tests
do.

## Code style

Match the style of the surrounding code: plain Python, clear names,
docstrings that state what a function guarantees, and tests that pin
behavior with known answers where possible. There is no separate
formatter config in the repository, so consistency with nearby code is
the guide.

## Conduct

Be respectful and constructive in issues and pull requests. Critique
code and evidence, not people. GitHub's community standards apply:
https://docs.github.com/en/site-policy/github-terms/github-community-guidelines

## Security issues

Please do not report vulnerabilities in public issues. See
[SECURITY.md](SECURITY.md) for the private reporting route.
