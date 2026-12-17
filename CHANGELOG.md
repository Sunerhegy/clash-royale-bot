# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

## [Unreleased]

## [2.1.0] - 2026-12-17

### Added
- Merge Tactics season 12: new unit costs, the second trait of every unit, new mode names, new menu and lobby images.
- Planner for buying and selling: it scores the whole position (stars, traits, possible merges, elixir, lives) for every
  shop card and takes the best action, including sales. It can use your card levels from `merge.unit_levels`.
- Buying and selling without fixed pauses. The bot looks again as soon as the shop has changed.
- Direct touch through the MuMu interface in merge rounds, about 30 ms per tap. Where the check fails, taps go through ADB.
- Ruler quest rewards are claimed during the game.
- Module "rewards": collects Pass Royale, crown, event and trophy road rewards between two merge games. Off by default, one
  switch per account, never taps an offer. "Choose a reward" stays for you. With a full inventory the surplus becomes gems.
  A second command only looks and collects nothing.
- Clan war: opens the Christmas gift on the result page and picks "Artig" (share). New, with little testing so far.

### Fixed
- Units with a lot of health and some dark units were not seen on the board or the bench.
- Own lives are checked against the length of the health bar, so a misread number no longer changes the plan.
- Golden orbs are collected, too.
- The bot returns by itself from the season tab and from the spectator view of an opponent.
- Captures for troubleshooting are deleted after 24 hours.

### Changed
- The project is now called Clash Royale Bot (repository `clash-royale-bot`); the README names Clash Royale and Merge Tactics.
- Clearer README graphics: numbered markers with a legend that light up one at a time, and step lists that highlight the active step.

## [2.0.0] - 2026-12-05

### Added
- First public release.
- Two engines with a shared core: ladder (template matching, KataCR troop detector, counter rules, REINFORCE policy net)
  and merge auto-battler (board model, Thompson sampling, ridge-regression buy learner).
- One mode per account (`ladder`, `merge`, `off`) in `config.local.json`, switchable in the Control Center without a restart.
  Accounts marked `protected` never play ladder.
- Clan war and card request modules, both off by default, plus a dashboard button that plays clan war on all accounts.
- Fast frame from the MuMu renderer during matches, ADB screenshots elsewhere.
- Windows installer that asks for the accounts and the ladder deck, lets you pick the game from the installed apps, reads
  the launch activity from the emulator, downloads the KataCR weights on request and installs the Bot Control Center
  first if it is missing.
- Any ladder deck: built-in elixir costs for about 100 cards, `ladder.card_costs` for the rest, and
  `installer/capture_cards.py` to capture hand card images for your own deck.
