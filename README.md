<p align="center">
  <img src=".sunerhegy/banner.svg" alt="Clash Royale Bot" width="100%" />
</p>

<p align="center"><samp>Windows 10/11 · Python 3.12 · MuMu Player 12 · NVIDIA GPU · MIT · 100% vibe coded</samp></p>
<p align="center"><samp><b>English</b> · <a href="README.de.md">Deutsch</a></samp></p>

A bot for Clash Royale on MuMu Player. It plays ladder matches and the Merge Tactics mode. Each account gets its own mode: ladder, merge or off. You can switch the mode in the [Bot Control Center](https://github.com/Sunerhegy/bot-control-center) between two matches, without a restart. If the dashboard is missing, the installer sets it up first.

> [!NOTE]
> This project is not affiliated with, endorsed or sponsored by Supercell. Clash Royale is a trademark of Supercell. Automating a game can break its terms of service and lead to account restrictions. Use it at your own risk.

## What it does

- **Ladder.** Plays ranked matches with a deck from the config. It reads hand cards, elixir, tower HP and the troops on the field, then picks a card and a tile.
- **Merge Tactics.** Plays the Merge Tactics mode (season 12): buys, merges, places and swaps units, sells for elixir and claims the ruler quest rewards. A planner values the whole position before every buy, and the bot learns after every game.
- **One mode per account.** `ladder`, `merge` or `off`, set in `config.local.json` or in the dashboard. Accounts marked `protected` never play ladder, whatever the mode says.
- **Clan war.** Plays the free war battles at a safe point in the lobby. A dashboard button runs all accounts one after another and closes the game afterwards. Off by default.
- **Card requests.** Requests a card in the clan chat when the game allows it. Off by default.
- **Free rewards.** Collects Pass Royale, crown, event and trophy road rewards between two merge games. Rewards where you have to choose stay for you. If the inventory is full, the game turns the surplus into gems. Off by default, with a switch per account.
- **Dashboard control.** Start and stop, live image, log, flow graph, history and every setting per account.
- **Never spends.** The code has no purchase logic: no gems, no shop, no offers. Nothing starts until you press Start.

## How it works

The bot reads the emulator screen, works out which screen it is on, decides and taps. Matches use a fast frame straight from the MuMu renderer; menus and the lobby use `adb screencap`.

### What it sees

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".sunerhegy/sees.svg" />
    <img src=".sunerhegy/sees-light.svg" alt="Two stylised screens with numbered markers. Ladder: screen, troops, tower HP, hand cards, elixir, chosen tile. Merge Tactics: mode symbol, phase, round and lives, own units with stars, shop with costs, elixir" width="100%" />
  </picture>
</p>

| | Ladder | Merge Tactics |
|:--|:--|:--|
| Hand / shop | 4 hand cards by template matching against images of your own deck | shop cards and their cost by template matching |
| Resources | elixir from the share of pink pixels in the elixir bar | elixir digits by template matching |
| Field | troops and towers from the KataCR detector (two YOLO models) | own units by their blue health bars, stars by the symbol next to the bar |
| Numbers | tower HP with EasyOCR in fixed regions above each tower | team size, lives and round from digit templates |
| Screen | lobby, matchmaking, match, result and dialogs from small UI crops | mode symbol, info window, placement and battle phase |

### One move, step by step

**Ladder**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".sunerhegy/turn-ladder.svg" />
    <img src=".sunerhegy/turn-ladder-light.svg" alt="One ladder move in seven steps: grab a frame, read the board, spot threats, pick a card, choose a tile, tap and check, learn" width="100%" />
  </picture>
</p>

<details><summary>As text</summary>

1. Grab the latest frame. The detector runs in its own thread, so the loop always reads the last finished result (74 ms on the GPU, about 1.4 s on the CPU).
2. Read hand cards, elixir and tower HP.
3. Look for threats: building targeters, swarms, air units near your towers.
4. Pick the cheapest card that answers the threat, or lead a push with a tank when nothing is coming.
5. Choose the tile from rules per card type (buildings centred in front of your tower, spells where they hit the most enemy units).
6. Tap, then check that the card left the hand and the elixir dropped.
7. After the match, read the result and update the policy net (REINFORCE, +1 win, −1 loss).

</details>

**Merge Tactics**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".sunerhegy/turn-merge.svg" />
    <img src=".sunerhegy/turn-merge-light.svg" alt="One Merge Tactics round in seven steps: read the round, fill the board, use equipment, swap, buy, arrange, learn" width="100%" />
  </picture>
</p>

<details><summary>As text</summary>

1. Read round, elixir, lives and team size.
2. Collect orbs, then move bench units to the board while there is room.
3. Place equipment by its effect.
4. Swap a stronger bench unit for the weakest unit on the board.
5. Buy what improves the whole position most: stars, active traits, pairs that can still merge and the elixir left. Units that help least are sold to pay for it.
6. Before the battle starts, place the units in rows: melee in front, ranged behind.
7. After the game, store the placement and update the unit values and strategy parameters.

</details>

### Under the hood

| Part | Technique |
|:--|:--|
| Capture | MuMu `external_renderer_ipc` shared memory (about 60 ms per frame), fallback `adb screencap` (1.4–3.4 s under load) |
| Vision | OpenCV template matching, colour masks, Ultralytics YOLO with the KataCR weights |
| Text | EasyOCR for tower HP and trophies |
| Ladder decisions | counter rules (building vs. building targeters, splash vs. swarms, anti-air vs. air) plus a small policy net trained with REINFORCE |
| Merge decisions | planner that scores every possible buy and sale for the current position, Thompson sampling per strategy parameter, Bayesian unit values, ridge regression on buy and sell actions vs. lives lost |
| Input | ADB taps and swipes; in merge rounds direct touch through the MuMu interface (about 30 ms per tap). One Android user per account inside a shared MuMu instance |
| Load | detection pauses outside matches; the bot slows down above a set CPU/GPU load (80 % at most) |

## Install

1. Download the latest [release](../../releases/latest) (or *Code → Download ZIP*) and unzip it.
2. Start the game's MuMu instance, then double-click `Install.bat`. It asks for your accounts (name, MuMu instance, Android user, mode, deck for ladder accounts), lets you pick the game from the apps installed on the instance and offers to download the troop detector.
3. For each ladder account, capture your hand cards once (see [Set up a ladder deck](#set-up-a-ladder-deck)). Then open the Bot Control Center, pick the Card Arena tile and an account, and press **Start**.

**Requirements:** Windows 10/11, [Python](https://www.python.org) 3.11–3.13 (the installer offers 3.12 through `winget`), MuMu Player 12 with a portrait 9:16 instance, the game installed with its language set to German, an NVIDIA GPU with CUDA 12 drivers (the detector also runs on the CPU, but slowly). The first install downloads about 3 GB of Python packages (PyTorch).

The installer checks for the dashboard (1.0.0 or newer) and installs it when needed: from a `Dashboard` folder next to this one, otherwise as a download from GitHub. It copies the bot to `<dashboard>\bots\card-arena`, creates a private Python environment and registers the bot. Running it again updates the code and keeps `config.local.json`, the detector and everything the bot has learned. `Uninstall.bat` removes the bot and saves `config.local.json` next to it as `config.local.backup.json`; `-VaultLoeschen` also deletes its data in the vault.

The troop detector is not part of this repo. To fetch it later:

```powershell
.venv\Scripts\python.exe installer\download_models.py
```

## Set up a ladder deck

The ladder engine recognises hand cards by comparing them with small images of your own cards, and it needs the elixir cost of every deck card.

1. Put your 8 cards into `accounts[].ladder.deck` (the installer asks for them). Names are lower case with underscores, evolution cards end in `_evo`: `hog_rider`, `the_log`, `skeletons_evo`.
2. Costs of about 100 common cards are built in. For any other card add `"card_costs": {"card_name": 4}` to the account's `ladder` section, otherwise the bot never plays it.
3. Start a training match or a friendly battle on that account and run the capture tool from the bot folder (`<dashboard>\bots\card-arena`):

```powershell
.venv\Scripts\python.exe installer\capture_cards.py --account account-1
```

It takes a frame like the bot does, cuts out the 4 hand cards and asks which deck card each slot shows. Repeat with new hands until it reports all 8 cards. It only reads the screen. Run it again after changing your deck.

Merge mode needs no setup: its unit images are part of the repo.

## Use

1. In the dashboard, pick an account and press **Start**. The bot opens the game on that account's Android user and plays its mode.
2. **Stop** ends the bot and closes the game on that account's Android user.
3. To switch a mode, change *Settings → General → Mode*. The bot picks it up before the next match.

## Configuration

Accounts live in `config.local.json` next to `main.py` (git ignores it; `config.example.json` shows the format):

| Key | Default | Meaning |
|:--|:--|:--|
| `app_package` | asked by the installer | Android package name of the game |
| `app_activity` | read from the emulator | launch activity |
| `emulator.mumu_path` | found by the installer | MuMu Player folder |
| `emulator.excluded_instances` | `[]` | instances the bot never touches |
| `notify.ntfy_topic` | empty | your own [ntfy](https://ntfy.sh) topic for pushes; empty means off |
| `accounts[].mode` | asked | `ladder`, `merge` or `off` |
| `accounts[].protected` | `true` for merge | never play ladder on this account |
| `accounts[].emulator` | asked | MuMu instance, Android user, ADB address |
| `accounts[].request_card` | empty | card to request in the clan chat (`hog_rider`, `goblin_gang` or `heal_spirit`; other cards need an image in `runtime/data/card_templates/clan/`) |
| `accounts[].ladder.deck` | asked | your 8 deck cards |
| `accounts[].ladder.card_costs` | `{}` | elixir costs for cards missing from the built-in table |
| `accounts[].ladder.trophy_goal` / `trophy_floor` | `0` | stop at the goal, pause below the floor (0 = off) |
| `accounts[].merge.hero` | empty | the hero you play with in merge mode; only `spirit_empress` changes behaviour (+1 elixir per merge) |
| `accounts[].merge.unit_levels` | `{}` | your card levels by the bot's German unit names, e.g. `{"Ritter": 9, "Riese": 11}`; the planner rates higher levels a little better |

In the dashboard, under **Custom**:

| Setting | Default | Meaning |
|:--|:--|:--|
| `allgemein.modus` | from the config | overrides the account's mode |
| `allgemein.reihenfolge` | requests, clan war, ladder, merge | order of the modules; the first one that is due runs |
| `allgemein.lastgrenze` | `80` | CPU/GPU load in percent above which the bot slows down (80 at most) |
| `clan_war.aktiv` | `false` | play free clan war battles |
| `requests.aktiv` | `false` | request cards |
| `rewards.aktiv` | `false` | collect free rewards between two merge games; from Bot Control Center 1.3.0 also a switch in the account header |
| `training.ergebnis_training` | `true` | update the ladder policy after each match |

## Project structure

```text
card-arena-bot/
├─ main.py          entry point (bot run, --publish, --discover, --dry-run, --aktion clankrieg)
├─ publish.py       builds manifest, settings schema and presets for the dashboard
├─ core/            shared parts: accounts and modes, device, flow, runtime, clan war run
├─ modules/         one file per mode: ladder, merge, clan_war, requests, rewards, training
├─ engine/ladder/   ladder engine: capture, recognition, detector, tactics, policy net
├─ engine/merge/    merge engine: board model, shop, learning model, fast frame
├─ discovery/       finds accounts on the emulator (read-only)
├─ runtime/         recognition templates; models and learned data are created here
├─ obsidian/        templates for the dashboard vault
├─ installer/       install.ps1, uninstall.ps1, setup_config.py, capture_cards.py, download_models.py
└─ Install.bat
```

The screen texts the bot reads are German today, so the game has to run in German.

## Thanks

- [KataCR](https://github.com/wty-yy/KataCR) by wty-yy, troop and tower detector weights and class list (MIT, see [third_party/KataCR-LICENSE](third_party/KataCR-LICENSE)); downloaded by the installer, not bundled
- CRBAB, an MIT-licensed open-source bot for the same game: several placement constants in `engine/ladder/placement.py` are adapted from it
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0, installed from PyPI, not bundled), [PyTorch](https://pytorch.org) (BSD-3-Clause), [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0)
- [OpenCV](https://opencv.org) (Apache-2.0), [NumPy](https://numpy.org) (BSD), [Pillow](https://python-pillow.org) (MIT-CMU), [adbutils](https://github.com/openatx/adbutils) (MIT), [PyYAML](https://pyyaml.org) (MIT)
- MuMu Player by NetEase, the emulator (not bundled)

## License

MIT © 2026 Sunerhegy, see [LICENSE](LICENSE).

<p align="center"><sub><a href="https://github.com/Sunerhegy">Sunerhegy</a> · Don't play. Manage your games.</sub></p>
