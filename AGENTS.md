# Package instructions

This is Mark Colley's standalone `myosuite-carla` package. Keep bridge code,
tests, examples and packaging here; MyoSuite and CARLA are separate dependencies.
Do not move the package into their repositories.

- Preserve lazy CARLA/MyoSuite imports and the public CPU/Gymnasium API.
- Use typed dataclass configurations, public MuJoCo APIs and MyoSuite's
  `ModelBuilder` for composition. Do not register environments here.
- New driving tasks must respect MyoSuite's CPU/mjlab contract and use
  `myosuite.make_env`; the bridge itself drives one CPU model and one vehicle.
- Test with `python -m pytest tests -q` against MyoSuite 3.2.0 and its `dev`
  branch. Verify the imported MuJoCo
  version matches its distribution. Physical tests must import `ModelBuilder`.
- Build with `python -m build`; check with `python -m ruff check src tests examples`
  and `python -m mypy src/myosuite_carla --ignore-missing-imports --follow-imports=skip`.
- Live validation targets CARLA 1.0 / UE5.8 and requires its matching server
  and client wheel. Explicit earlier releases keep separate reports.
  Record the actual build, commands and results in `VALIDATION.md`; doubles and
  skipped tests are not evidence of a live CARLA pass.
- Keep commit authorship with the human owner. Do not add AI coauthor trailers.

<!-- agent-standards:defects:start -->
## Report and fix defects that you encounter

Prepare a fix for every defect that you encounter while working in this repository, including defects outside the current task. Keep each fix on its own branch.

1. Reproduce the defect with a minimal example: the input, the command, the versions, the observed result, and the expected result.
2. Search the open and closed issues and pull requests. Use the existing issue if there is one.
3. Otherwise, create an issue first. Include the reproducible example.
4. Then create a pull request that links the issue. Include the reproducible example as a test that fails without the fix. If the repository has no tests, give the commands and both results in the description. This section is the maintainer's request for such pull requests.

Do the same for a defect in an upstream package that you encounter while using this repository, if the policy of that project allows contributions from agents. Read its contribution guidelines first, follow its process, and respect its limits. If the policy does not allow them or does not mention them, give the reproducible example and the proposed fix to the person you work for.

Report security vulnerabilities privately. Keep participant data and content from private repositories out of public issues and pull requests.
<!-- agent-standards:defects:end -->
