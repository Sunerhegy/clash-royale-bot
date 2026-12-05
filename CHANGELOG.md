# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

## [Unreleased]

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
