"""Class list of the KataCR troop detector (MIT licence, github.com/wty-yy/KataCR).
Taken from katacr/constants/label_list.py (137 classes): class names and categories only, no model weights
(the installer downloads those).
"""

from __future__ import annotations

unit_list = [
    'king-tower', 'queen-tower', 'cannoneer-tower', 'dagger-duchess-tower',
    'dagger-duchess-tower-bar', 'tower-bar', 'king-tower-bar', 'bar', 'bar-level',
    'clock', 'emote', 'text', 'elixir', 'selected', 'skeleton-king-bar',
    'skeleton', 'skeleton-evolution', 'electro-spirit', 'fire-spirit', 'ice-spirit',
    'heal-spirit', 'goblin', 'spear-goblin', 'bomber', 'bat', 'bat-evolution',
    'zap', 'giant-snowball', 'ice-golem', 'barbarian-barrel', 'barbarian',
    'barbarian-evolution', 'wall-breaker', 'rage', 'the-log', 'archer', 'arrows',
    'knight', 'knight-evolution', 'minion', 'cannon', 'skeleton-barrel',
    'firecracker', 'firecracker-evolution', 'royal-delivery', 'royal-recruit',
    'royal-recruit-evolution', 'tombstone', 'mega-minion', 'dart-goblin',
    'earthquake', 'elixir-golem-big', 'elixir-golem-mid', 'elixir-golem-small',
    'goblin-barrel', 'guard', 'clone', 'tornado', 'miner', 'dirt', 'princess',
    'ice-wizard', 'royal-ghost', 'bandit', 'fisherman', 'skeleton-dragon',
    'mortar', 'mortar-evolution', 'tesla', 'fireball', 'mini-pekka', 'musketeer',
    'goblin-cage', 'goblin-brawler', 'valkyrie', 'battle-ram', 'battle-ram-evolution',
    'bomb-tower', 'bomb', 'flying-machine', 'hog-rider', 'battle-healer', 'furnace',
    'zappy', 'baby-dragon', 'dark-prince', 'freeze', 'poison', 'hunter',
    'goblin-drill', 'electro-wizard', 'inferno-dragon', 'phoenix-big',
    'phoenix-egg', 'phoenix-small', 'magic-archer', 'lumberjack', 'night-witch',
    'mother-witch', 'hog', 'golden-knight', 'skeleton-king', 'mighty-miner',
    'rascal-boy', 'rascal-girl', 'giant', 'goblin-hut', 'inferno-tower', 'wizard',
    'royal-hog', 'witch', 'balloon', 'prince', 'electro-dragon', 'bowler',
    'executioner', 'axe', 'cannon-cart', 'ram-rider', 'graveyard', 'archer-queen',
    'monk', 'royal-giant', 'royal-giant-evolution', 'elite-barbarian', 'rocket',
    'barbarian-hut', 'elixir-collector', 'giant-skeleton', 'lightning',
    'goblin-giant', 'x-bow', 'sparky', 'pekka', 'electro-giant', 'mega-knight',
    'lava-hound', 'lava-pup', 'golem', 'golemite', 'little-prince',
    'royal-guardian', 'archer-evolution', 'ice-spirit-evolution',
    'valkyrie-evolution', 'bomber-evolution', 'wall-breaker-evolution',
    'evolution-symbol', 'mirror', 'tesla-evolution', 'goblin-ball',
    'skeleton-king-skill', 'tesla-evolution-shock', 'ice-spirit-evolution-symbol',
    'zap-evolution',
]
idx2unit = dict(enumerate(unit_list))
unit2idx = {name: idx for idx, name in enumerate(unit_list)}

tower_unit_list = ['king-tower', 'queen-tower', 'cannoneer-tower', 'dagger-duchess-tower']

# HP bar classes: the fill level of these boxes (not the number) can be read by colour share like
# elixir_reader.py, for a rough relative HP estimate per detected tower.
tower_bar_unit_list = ['tower-bar', 'king-tower-bar', 'dagger-duchess-tower-bar']

other_unit_list = [
    'bar', 'bar-level', 'clock', 'dagger-duchess-tower-bar', 'elixir', 'emote',
    'evolution-symbol', 'ice-spirit-evolution-symbol', 'king-tower-bar',
    'skeleton-king-bar', 'text', 'tower-bar',
]

# Anything that is neither tower nor UI element counts as troop/spell (enough for own/enemy;
# air vs. ground does not matter here).
non_troop_classes = set(tower_unit_list) | set(tower_bar_unit_list) | set(other_unit_list)
troop_unit_list = [u for u in unit_list if u not in non_troop_classes and u != 'selected']
